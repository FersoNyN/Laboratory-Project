#Using streamlit, pandas and plotly, where pandas handles the summary tables, plotly generates interactive charts, and streamlit displays the interface on the browser.
#To run: py -m streamlit run traffic_analytics.py

from datetime import datetime
from pathlib import Path
import json
import plotly.graph_objects as go
from evaluation_data import load_evaluation, load_error_details
import pandas as pd
import plotly.express as px
import psycopg
import streamlit as st


LABEL_SUMMARY_SQL = """
SELECT original_label, COUNT(*) AS flow_count, MIN(observed_at) AS first_seen, MAX(observed_at) AS last_seen
FROM network_flows GROUP BY original_label ORDER BY flow_count DESC, original_label
"""

IMPORT_SUMMARY_SQL = """
SELECT id AS batch_id, source_file, row_count
FROM import_batches ORDER BY id
"""

COLORS = {"Benign": "#0e9e13", "Labeled attack": "#8a0f1b", "Unlabeled": "#474747"}


def prepare_label_summary(records):
    # Calculate percentages 
    frame = pd.DataFrame(
        records, columns=["original_label", "flow_count", "first_seen", "last_seen"]
    )
    if frame.empty:
        frame["traffic_class"] = pd.Series(dtype="str")
        frame["percentage"] = pd.Series(dtype="float64")
        return frame

    frame["flow_count"] = frame["flow_count"].astype("int64")
    # Preserve the source label for inspection and export and normalize only to identify BENIGN as anyother label is an attack category
    labels = frame["original_label"].fillna("").astype(str).str.strip()
    frame["traffic_class"] = labels.map(
        lambda value: "Unlabeled" if not value else
        ("Benign" if value.upper() == "BENIGN" else "Labeled attack")
    )
    total = int(frame["flow_count"].sum())
    frame["percentage"] = frame["flow_count"] * 100.0 / total if total else 0.0
    return frame


def render_overview(labels, imports):
    if labels.empty or int(labels["flow_count"].sum()) == 0:
        st.info("No flows match the applied filters.")
        return

    total = int(labels["flow_count"].sum())
    classes = labels.groupby("traffic_class", as_index=False)["flow_count"].sum()
    class_counts = classes.set_index("traffic_class")["flow_count"].to_dict()
    benign = int(class_counts.get("Benign", 0))
    attacks = int(class_counts.get("Labeled attack", 0))
    unknown = int(class_counts.get("Unlabeled", 0))

    columns = st.columns(4)
    columns[0].metric("Total flows", f"{total:,}")
    columns[1].metric("Benign flows", f"{benign:,}")
    columns[2].metric("Labeled attack flows", f"{attacks:,}")
    columns[3].metric("Attack share of all flows", f"{attacks / total:.2%}")
    st.caption(
        f"Benign share: {benign / total:.2%}"
    )
    if unknown:
        st.warning(
            f"{unknown:,}. Flows have missing or empty labels. They are shown as "
            "unlabeled and are included in the total, but not counted as attacks."
        )

    st.divider()
    left, right = st.columns([1, 1.5])
    with left:
        st.subheader("Traffic composition")
        figure = px.pie(
            classes, names="traffic_class", values="flow_count", hole=0.68,
            color="traffic_class", color_discrete_map=COLORS,
        )
        figure.update_traces(
            textinfo="percent", textposition="outside",
            hovertemplate="%{label}<br>%{value:,.0f} flows<br>%{percent}<extra></extra>",
        )
        figure.update_layout(
            height=390, margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
        )
        st.plotly_chart(figure, width="stretch")

    with right:
        st.subheader("Labeled attack categories")
        log_scale = st.checkbox("Use logarithmic count scale", value=False)
        attack_labels = labels.loc[labels["traffic_class"] == "Labeled attack"].copy()
        if attack_labels.empty:
            st.info("There are no attack-labeled flows in this database.")
        else:
            attack_labels["display_label"] = attack_labels["original_label"].astype(str)
            attack_labels = attack_labels.sort_values("flow_count")
            figure = px.bar(
                attack_labels, x="flow_count", y="display_label", orientation="h",
                log_x=log_scale, color_discrete_sequence=[COLORS["Labeled attack"]],
                labels={"flow_count": "Flow records", "display_label": ""},
            )
            figure.update_traces(
                hovertemplate="%{y}<br>%{x:,.0f} labeled flows<extra></extra>"
            )
            figure.update_layout(
                height=max(390, 28 * len(attack_labels) + 80),
                margin=dict(l=10, r=20, t=20, b=30),
                yaxis=dict(categoryorder="array", categoryarray=attack_labels["display_label"].tolist()),
            )
            st.plotly_chart(figure, width="stretch")

    st.subheader("All source labels")
    table = labels[["original_label", "traffic_class", "flow_count", "percentage"]].copy()
    table["original_label"] = table["original_label"].map(
        lambda value: "(missing or empty label)" if pd.isna(value) or not str(value).strip()
        else str(value)
    )
    table.columns = ["Source label", "Traffic class", "Flows", "Share of all flows (%)"]
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button(
        "Download All source labels (CSV)",
        table.to_csv(index=False).encode("utf-8-sig"),
        file_name="zeng_label_summary.csv", mime="text/csv",
    )

    with st.expander("Imported files and query details"):
        st.dataframe(imports, hide_index=True, width="stretch")


# Only these fixed expressions are used in SQL; filter values use parameters.
TRAFFIC_CLASS_SQL = """CASE
 WHEN original_label IS NULL OR BTRIM(original_label) = '' THEN 'Unlabeled'
 WHEN UPPER(BTRIM(original_label)) = 'BENIGN' THEN 'Benign'
 ELSE 'Labeled attack' END"""
INTERVALS = {"5 minutes": "5 minutes", "15 minutes": "15 minutes", "1 hour": "1 hour", "1 day": "1 day"}
PROTOCOLS = {0: "Other / unclassified (0)", 1: "ICMP (1)", 6: "TCP (6)", 17: "UDP (17)"}


def connect_database(settings):
    connection = psycopg.connect(
        **settings, connect_timeout=10, application_name="zeng_traffic_analytics",
        options="-c statement_timeout=120000",
    )
    connection.read_only = True
    connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    return connection


def load_filter_options(settings):
    with connect_database(settings) as connection, connection.cursor() as cursor:
        cursor.execute(IMPORT_SUMMARY_SQL)
        imports = pd.DataFrame(cursor.fetchall(), columns=["batch_id", "source_file", "row_count"])
        cursor.execute("SELECT DISTINCT protocol FROM network_flows ORDER BY protocol")
        protocols = [row[0] for row in cursor.fetchall() if row[0] is not None]
        cursor.execute("SELECT DISTINCT original_label FROM network_flows ORDER BY original_label")
        labels = [row[0] for row in cursor.fetchall() if row[0] is not None]
        cursor.execute("SELECT MIN(observed_at), MAX(observed_at) FROM network_flows")
        bounds = cursor.fetchone()
    return imports, protocols, labels, bounds


def build_where(filters):
    clauses, parameters = [], []
    for column, key in [("import_batch_id", "batches"), ("protocol", "protocols"), ("original_label", "labels")]:
        if filters[key]:
            clauses.append(f"{column} = ANY(%s)")
            parameters.append(filters[key])
    if filters.get("start") is not None:
        clauses.append("observed_at >= %s")
        parameters.append(filters["start"])
    if filters.get("end") is not None:
        clauses.append("observed_at < %s")
        parameters.append(filters["end"])
    if filters.get("port") is not None:
        clauses.append("destination_port = %s")
        parameters.append(filters["port"])
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), parameters


def load_analytics(settings, filters):
    where, parameters = build_where(filters)
    with connect_database(settings) as connection, connection.cursor() as cursor:
        def query(sql, columns, prefix=()):
            cursor.execute(sql, [*prefix, *parameters])
            return pd.DataFrame(cursor.fetchall(), columns=columns)

        labels = query(
            "SELECT original_label, COUNT(*), MIN(observed_at), MAX(observed_at) FROM network_flows"
            + where + " GROUP BY original_label ORDER BY COUNT(*) DESC, original_label",
            ["original_label", "flow_count", "first_seen", "last_seen"],
        )
        labels = prepare_label_summary(labels.itertuples(index=False, name=None))
        protocols = query(
            f"SELECT protocol, {TRAFFIC_CLASS_SQL} AS traffic_class, COUNT(*) FROM network_flows"
            + where + " GROUP BY protocol, traffic_class ORDER BY COUNT(*) DESC",
            ["protocol", "traffic_class", "flow_count"],
        )
        ports = query(
            "SELECT protocol, destination_port, COUNT(*) AS flows, "
            f"COUNT(*) FILTER (WHERE ({TRAFFIC_CLASS_SQL}) = 'Labeled attack') AS attacks "
            "FROM network_flows" + where
            + " GROUP BY protocol, destination_port ORDER BY flows DESC, protocol, destination_port LIMIT 20",
            ["protocol", "destination_port", "flow_count", "attack_count"],
        )
        connections = query(
            "SELECT source_ip::text, destination_ip::text, protocol, destination_port, COUNT(*) AS flows, "
            f"COUNT(*) FILTER (WHERE ({TRAFFIC_CLASS_SQL}) = 'Labeled attack'), "
            "MIN(observed_at), MAX(observed_at) FROM network_flows" + where
            + " GROUP BY source_ip, destination_ip, protocol, destination_port "
            "ORDER BY flows DESC, source_ip, destination_ip, protocol, destination_port LIMIT 200",
            ["source_ip", "destination_ip", "protocol", "destination_port", "flow_count", "attack_count", "first_seen", "last_seen"],
        )
        timeline = query(
            "SELECT date_bin(%s::interval, observed_at, TIMESTAMP '2000-01-01') AS time_bucket, "
            f"{TRAFFIC_CLASS_SQL} AS traffic_class, COUNT(*) FROM network_flows" + where
            + (" AND " if where else " WHERE ") + "observed_at IS NOT NULL "
            "GROUP BY time_bucket, traffic_class ORDER BY time_bucket, traffic_class",
            ["time_bucket", "traffic_class", "flow_count"], [INTERVALS[filters["interval"]]],
        )
        # Separate categories retain the original dataset attack names.
        attack_timeline = query(
            "SELECT date_bin(%s::interval, observed_at, TIMESTAMP '2000-01-01') AS time_bucket, "
            "original_label, COUNT(*) FROM network_flows" + where
            + (" AND " if where else " WHERE ")
            + f"observed_at IS NOT NULL AND ({TRAFFIC_CLASS_SQL}) = 'Labeled attack' "
            "GROUP BY time_bucket, original_label ORDER BY time_bucket, original_label",
            ["time_bucket", "original_label", "flow_count"], [INTERVALS[filters["interval"]]],
        )
    return dict(labels=labels, protocols=protocols, ports=ports, connections=connections,
                timeline=timeline, attack_timeline=attack_timeline)


def protocol_name(value):
    return "Unknown" if pd.isna(value) else PROTOCOLS.get(int(value), f"Protocol {int(value)}")


def export_table(frame, filename):
    st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button("Download CSV", frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=filename, mime="text/csv", key=filename)


def render_connections(result):
    st.subheader("Traffic by protocol")
    protocols = result["protocols"].copy()
    if protocols.empty:
        st.info("No flows match the applied filters.")
        return
    protocols["protocol_name"] = protocols["protocol"].map(protocol_name)
    st.plotly_chart(px.bar(protocols, x="protocol_name", y="flow_count", color="traffic_class",
                          color_discrete_map=COLORS, labels={"protocol_name": "Protocol", "flow_count": "Flows"}), width="stretch")
    st.subheader("Top 20 destination ports by flow count")
    ports = result["ports"].copy()
    ports["connection_type"] = ports.apply(lambda row: f"{protocol_name(row['protocol'])} / port {int(row['destination_port']) if pd.notna(row['destination_port']) else 'unknown'}", axis=1)
    st.plotly_chart(px.bar(ports, x="flow_count", y="connection_type", orientation="h",
                          color_discrete_sequence=[COLORS["Benign"]],
                          hover_data=["attack_count"], labels={"flow_count": "Flows", "connection_type": ""})
                    .update_layout(yaxis=dict(autorange="reversed")), width="stretch")
    export_table(ports, "zeng_port_summary.csv")
    st.subheader("Top 200 communication patterns")
    st.caption("Grouped by protocol and destination port. Source ports are combined.")
    frame = result["connections"].copy()
    export_table(frame, "zeng_connection_patterns.csv")


def render_time(result, interval):
    st.subheader("Traffic over time")
    timeline = result["timeline"]
    if timeline.empty:
        st.info("No timestamped flows match the applied filters.")
        return
    # Reindex empty buckets to prevent lines bridging unrecorded periods.
    for frame, category, title in [
        (timeline, "traffic_class", "Benign and labeled attack traffic"),
        (result["attack_timeline"], "original_label", "Labeled attack categories over time"),
    ]:
        st.write(title)
        if frame.empty:
            st.info("No labeled attacks in the selected traffic.")
            continue
        grid = pd.date_range(timeline.time_bucket.min(), timeline.time_bucket.max(),
                             freq={"5 minutes": "5min", "15 minutes": "15min", "1 hour": "1h", "1 day": "1D"}[interval])
        wide = frame.pivot(index="time_bucket", columns=category, values="flow_count").reindex(grid).fillna(0)
        wide.index.name = "time_bucket"
        chart = wide.reset_index().melt(id_vars="time_bucket", var_name=category, value_name="flow_count")
        st.plotly_chart(px.line(chart, x="time_bucket", y="flow_count", color=category,
                               color_discrete_map=COLORS if category == "traffic_class" else None,
                               labels={"time_bucket": "Recorded time", "flow_count": "Flows"}), width="stretch")
    export_table(timeline, "zeng_traffic_timeline.csv")



# Feature names are restricted to retained CIC-IDS2017 statistics.
# Display conversion applies after extraction; stored values are untouched.
FEATURES = {
    "flow_duration": ("Flow duration", "seconds", 1_000_000.0),
    "total_fwd_packets": ("Forward packets per flow", "packets", 1.0),
    "total_backward_packets": ("Backward packets per flow", "packets", 1.0),
    "total_length_of_fwd_packets": ("Forward bytes per flow", "bytes", 1.0),
    "total_length_of_bwd_packets": ("Backward bytes per flow", "bytes", 1.0),
    "flow_bytes_s": ("Flow byte rate", "bytes/second", 1.0),
    "flow_packets_s": ("Flow packet rate", "packets/second", 1.0),
    "packet_length_mean": ("Mean packet length per flow", "bytes", 1.0),
}


def feature_base_sql(filters, feature, max_rows=None):
    if feature not in FEATURES:
        raise ValueError("Unsupported feature")
    if max_rows not in (None, 100_000):
        raise ValueError("Unsupported preview size")
    where, parameters = build_where(filters)
    # Limit before reading JSONB in preview mode; never load complete flow objects.
    limit = " LIMIT 100000" if max_rows is not None else ""
    sql = f"""WITH selected AS (
        SELECT original_label, observed_at, features
        FROM network_flows {where} {limit}
    ), extracted AS MATERIALIZED (
        SELECT original_label, observed_at, {TRAFFIC_CLASS_SQL} AS traffic_class,
               features -> %s::text AS raw_json
        FROM selected
    ), measured AS MATERIALIZED (
        SELECT original_label, observed_at, traffic_class,
          CASE WHEN jsonb_typeof(raw_json) = 'number' THEN
            CASE WHEN raw_json::numeric BETWEEN 0 AND 1e100
                 THEN (raw_json::numeric / %s::numeric)::double precision END
          END AS value
        FROM extracted
    ) """
    return sql, [*parameters, feature, FEATURES[feature][2]]


FEATURE_AGGREGATES_SQL = """,
summary_stats AS (
    SELECT original_label, traffic_class, COUNT(*) AS selected_flows,
           COUNT(value) AS valid_flows, COUNT(*) - COUNT(value) AS excluded_flows,
           AVG(value) AS mean,
           percentile_cont(ARRAY[0.25, 0.5, 0.75]) WITHIN GROUP (ORDER BY value) AS quartiles
    FROM measured GROUP BY original_label, traffic_class
), summary AS (
    SELECT original_label, traffic_class, selected_flows, valid_flows, excluded_flows,
           mean, quartiles[1] AS q1, quartiles[2] AS median, quartiles[3] AS q3
    FROM summary_stats ORDER BY traffic_class, original_label
), bounds AS (
    SELECT GREATEST(COALESCE(MAX(LOG(1 + value)), 0), 1e-9) AS upper
    FROM measured WHERE value IS NOT NULL
), histogram AS (
    SELECT traffic_class,
           LEAST(29, FLOOR(LOG(1 + value) / upper * 30)::int) AS bin,
           upper, COUNT(*) AS flow_count
    FROM measured CROSS JOIN bounds WHERE value IS NOT NULL
    GROUP BY traffic_class, bin, upper ORDER BY bin, traffic_class
), timeline AS (
    SELECT date_bin(%s::interval, observed_at, TIMESTAMP '2000-01-01') AS time_bucket,
           traffic_class, AVG(value) AS mean, COUNT(value) AS valid_flows
    FROM measured WHERE value IS NOT NULL AND observed_at IS NOT NULL
    GROUP BY time_bucket, traffic_class ORDER BY time_bucket, traffic_class
)
SELECT jsonb_build_object(
    'summary', COALESCE((SELECT jsonb_agg(to_jsonb(s)) FROM summary s), '[]'::jsonb),
    'histogram', COALESCE((SELECT jsonb_agg(to_jsonb(h)) FROM histogram h), '[]'::jsonb),
    'timeline', COALESCE((SELECT jsonb_agg(to_jsonb(t)) FROM timeline t), '[]'::jsonb)
)
"""


def load_feature_analytics(settings, filters, feature, max_rows=None):
    base, parameters = feature_base_sql(filters, feature, max_rows)
    with connect_database(settings) as connection, connection.cursor() as cursor:
        # Shared materialized CTEs extract each selected JSONB value just once.
        cursor.execute(base + FEATURE_AGGREGATES_SQL,
                       [*parameters, INTERVALS[filters["interval"]]])
        data = cursor.fetchone()[0]
    summary = pd.DataFrame(data["summary"], columns=[
        "original_label", "traffic_class", "selected_flows", "valid_flows", "excluded_flows",
        "mean", "q1", "median", "q3"])
    histogram = pd.DataFrame(data["histogram"], columns=["traffic_class", "bin", "upper", "flow_count"])
    timeline = pd.DataFrame(data["timeline"], columns=["time_bucket", "traffic_class", "mean", "valid_flows"])
    if not timeline.empty:
        timeline["time_bucket"] = pd.to_datetime(timeline["time_bucket"])
        timeline = timeline.sort_values(["time_bucket", "traffic_class"])
    return dict(summary=summary, histogram=histogram, timeline=timeline)


def show_feature_query_error(error):
    if error.sqlstate == "57014":
        st.error("PostgreSQL canceled the feature calculation. If it reached the 120-second limit, "
                 "use Quick preview or apply a narrower time range before retrying.")
    else:
        st.error("PostgreSQL could not calculate the feature charts. See the database error below.")
    with st.expander("Database error details", expanded=True):
        st.write(f"SQLSTATE: {error.sqlstate or 'unavailable'}")
        st.code(error.diag.message_primary or "No server message was returned.", language=None)


def render_feature_charts(result, feature, interval):
    title, unit, _ = FEATURES[feature]
    summary, histogram, timeline = (result[k].copy() for k in ["summary", "histogram", "timeline"])
    if summary.empty:
        st.info("No flows match the applied filters.")
        return
    valid = int(summary.valid_flows.sum())
    excluded = int(summary.excluded_flows.sum())
    st.caption(f"{title} ({unit}) · {valid:,} valid flows · {excluded:,} excluded values.")
    if not valid:
        st.info("This feature has no usable values in the selected traffic.")
        export_table(summary, "zeng_feature_summary.csv")
        return
    st.subheader("Feature distribution by traffic class")
    # Include empty bins so each class uses the same continuous range.
    upper = float(histogram.upper.iloc[0])
    grid = pd.MultiIndex.from_product([histogram.traffic_class.unique(), range(30)], names=["traffic_class", "bin"])
    counts = histogram.set_index(["traffic_class", "bin"])[["flow_count"]].reindex(grid, fill_value=0).reset_index()
    counts["percentage"] = counts.flow_count / counts.groupby("traffic_class").flow_count.transform("sum") * 100
    counts["bin_midpoint"] = (counts["bin"] + 0.5) * upper / 30
    counts["lower_value"] = 10 ** (counts["bin"] * upper / 30) - 1
    counts["upper_value"] = 10 ** ((counts["bin"] + 1) * upper / 30) - 1
    figure = px.line(counts, x="bin_midpoint", y="percentage", color="traffic_class", markers=True,
                     color_discrete_map=COLORS, hover_data=["flow_count", "lower_value", "upper_value"],
                     labels={"bin_midpoint": f"log10(1 + {title} in {unit})", "percentage": "Valid flows within class (%)"})
    st.plotly_chart(figure, width="stretch")
    st.subheader("Median by source label")
    st.caption("Compare typical flow values across labels. Hover to see the mean and middle 50% range (Q1–Q3).")
    usable = summary.loc[summary.valid_flows > 0].copy()
    usable["source_label"] = usable.original_label.fillna("(missing label)").replace(r"^\s*$", "(empty label)", regex=True)
    usable = usable.sort_values("median")
    figure = px.bar(usable, x="median", y="source_label", orientation="h", color="traffic_class",
                     color_discrete_map=COLORS, hover_data=["mean", "q1", "q3", "valid_flows"],
                     labels={"median": f"Median ({unit})", "source_label": "Source label"})
    figure.update_layout(height=max(360, len(usable) * 28 + 90))
    st.plotly_chart(figure, width="stretch")
    st.subheader("Average feature value over time")
    st.caption(f"Mean per flow in each {interval} bucket, grouped by dataset traffic class.")
    if timeline.empty:
        st.info("No valid timestamped feature values match the applied filters.")
    else:
        frequency = {"5 minutes": "5min", "15 minutes": "15min", "1 hour": "1h", "1 day": "1D"}[interval]
        times = pd.date_range(timeline.time_bucket.min(), timeline.time_bucket.max(), freq=frequency)
        index = pd.MultiIndex.from_product([times, timeline.traffic_class.unique()], names=["time_bucket", "traffic_class"])
        chart = timeline.set_index(["time_bucket", "traffic_class"]).reindex(index).reset_index()
        # Missing averages stay NaN: they are not zero measurements.
        st.plotly_chart(px.line(chart, x="time_bucket", y="mean", color="traffic_class",
                               color_discrete_map=COLORS, hover_data=["valid_flows"],
                               labels={"time_bucket": "Recorded time", "mean": f"Mean ({unit})"}), width="stretch")
    export_table(summary, "zeng_feature_summary.csv")


def render_features(settings, filters):
    st.subheader("Explore stored traffic features")
    feature = st.selectbox("Traffic feature", list(FEATURES), format_func=lambda key: f"{FEATURES[key][0]} ({FEATURES[key][1]})")
    mode = st.radio("Feature calculation scope",
                    ["Quick preview (up to 100,000 matching flows)", "All matching flows"],
                    help="Preview limits the selected records before extracting JSONB values. "
                         "All matching flows calculates exact summaries for the applied filters.")
    max_rows = 100_000 if mode.startswith("Quick preview") else None
    if max_rows:
        st.info("Preview uses up to 100,000 matching records so it may omit information.")
    signature = (feature, repr(filters), max_rows, settings["host"], settings["port"], settings["dbname"], settings.get("user"))
    if st.button("Calculate feature charts"):
        st.session_state.pop("feature_result", None)
        try:
            with st.spinner("Extracting the selected feature once and calculating the charts..."):
                result = load_feature_analytics(settings, filters, feature, max_rows)
            st.session_state["feature_result"] = (signature, result)
        except psycopg.Error as error:
            show_feature_query_error(error)
            return
    saved = st.session_state.get("feature_result")
    if not saved or saved[0] != signature:
        return
    count = int(saved[1]["summary"].selected_flows.sum())
    st.caption(f"Calculation scope: {mode} · {count:,} records used before excluding unavailable measurements.")
    render_feature_charts(saved[1], feature, filters["interval"])


PREDICTION_COLORS = {"BENIGN": COLORS["Benign"], "ATTACK": COLORS["Labeled attack"]}


def load_security_models(settings):
    with connect_database(settings) as connection, connection.cursor() as cursor:
        cursor.execute("SELECT model_version, COUNT(*), MAX(predicted_at) FROM prediction_results "
                       "GROUP BY model_version ORDER BY MAX(predicted_at) DESC, model_version")
        return cursor.fetchall()


def security_where(options):
    clauses = ["p.model_version = %s", "p.attack_probability >= %s"]
    parameters = [options["model"], options["minimum_score"]]
    for column, key in [("p.predicted_class", "classes"), ("e.severity", "severities"), ("e.status", "statuses")]:
        if options[key]:
            clauses.append(column + " = ANY(%s)")
            parameters.append(options[key])
    if options["search"].strip():
        clauses.append("STRPOS(LOWER(CONCAT_WS(' ', f.id::text, f.source_ip::text, f.destination_ip::text, "
                       "f.source_port::text, f.destination_port::text, f.protocol::text, f.original_label)), LOWER(%s)) > 0")
        parameters.append(options["search"].strip())
    return " WHERE " + " AND ".join(clauses), parameters


def load_security(settings, traffic_filters, options):
    flow_where, flow_parameters = build_where(traffic_filters)
    scope = "WITH scoped AS (SELECT * FROM network_flows" + flow_where + ") "
    matched_where, matched_parameters = security_where(options)
    joined = " FROM scoped f JOIN prediction_results p ON p.network_flow_id = f.id " \
             "LEFT JOIN security_events e ON e.prediction_id = p.id "
    with connect_database(settings) as connection, connection.cursor() as cursor:
        # Coverage is model-specific and deliberately excludes prediction-level filters.
        cursor.execute(scope + "SELECT COUNT(*) AS total_flows, COUNT(p.id) AS scored_flows FROM scoped f "
                       "LEFT JOIN prediction_results p ON p.network_flow_id = f.id AND p.model_version = %s",
                       [*flow_parameters, options["model"]])
        total, scored = cursor.fetchone()
        cursor.execute(scope + "SELECT p.predicted_class, COUNT(*) AS flows, COUNT(e.id) AS events"
                       + joined + matched_where + " GROUP BY p.predicted_class ORDER BY p.predicted_class",
                       [*flow_parameters, *matched_parameters])
        composition = pd.DataFrame(cursor.fetchall(), columns=["predicted_class", "flows", "events"])
        cursor.execute(scope + "SELECT date_bin(%s::interval, f.observed_at, TIMESTAMP '2000-01-01') AS bucket, "
                       "p.predicted_class, COUNT(*)" + joined + matched_where
                       + " AND f.observed_at IS NOT NULL GROUP BY bucket, p.predicted_class ORDER BY bucket, p.predicted_class",
                       [*flow_parameters, INTERVALS[traffic_filters["interval"]], *matched_parameters])
        timeline = pd.DataFrame(cursor.fetchall(), columns=["time_bucket", "predicted_class", "flows"])
        cursor.execute(scope + "SELECT FLOOR(p.attack_probability * 10)::int AS score_bin, "
                       "p.predicted_class, COUNT(*)" + joined + matched_where
                       + " GROUP BY score_bin, p.predicted_class ORDER BY score_bin, p.predicted_class",
                       [*flow_parameters, *matched_parameters])
        scores = pd.DataFrame(cursor.fetchall(), columns=["score_bin", "predicted_class", "flows"])
        cursor.execute(scope + "SELECT p.id, f.id, f.observed_at, f.source_ip::text, f.source_port, "
                       "f.destination_ip::text, f.destination_port, f.protocol, f.original_label, "
                       "p.predicted_class, p.attack_probability, e.severity, e.status, p.predicted_at, p.explanation"
                       + joined + matched_where
                       + " ORDER BY p.attack_probability DESC, p.id DESC LIMIT 100 OFFSET %s",
                       [*flow_parameters, *matched_parameters, (options["page"] - 1) * 100])
        rows = pd.DataFrame(cursor.fetchall(), columns=["prediction_id", "flow_id", "observed_at", "source_ip", "source_port",
                            "destination_ip", "destination_port", "protocol", "source_label", "predicted_class",
                            "attack_probability", "severity", "event_status", "predicted_at", "explanation"])
    return dict(total=int(total), scored=int(scored), composition=composition, timeline=timeline, scores=scores, rows=rows)


def explanation_table(explanation):
    if not isinstance(explanation, dict):
        return pd.DataFrame()
    records = []
    for rule in explanation.get("rules", []):
        if isinstance(rule, dict):
            records.append({"Feature": rule.get("feature"), "Value used": rule.get("value"),
                            "Comparison": rule.get("operator"), "Threshold": rule.get("threshold"),
                            "Missing value filled": bool(rule.get("imputed", False))})
    return pd.DataFrame(records)


def render_security_results(result, options, interval):
    total, scored = result["total"], result["scored"]
    cols = st.columns(3)
    cols[0].metric("Traffic flows in scope", f"{total:,}")
    cols[1].metric("Scored by selected model", f"{scored:,}")
    cols[2].metric("Prediction coverage", f"{scored / total:.2%}" if total else "—")
    st.caption(f"Coverage uses applied sidebar traffic filters and the selected model. {total - scored:,} flows in scope are unscored. "
               "Unscored flows are not counted as benign.")
    composition = result["composition"]
    matched = int(composition.flows.sum())
    attacks = int(composition.loc[composition.predicted_class == "ATTACK", "flows"].sum())
    cols = st.columns(4)
    for col, name, count in zip(cols, ["Matching predictions", "Predicted attacks", "Predicted benign", "Linked review events"],
                               [matched, attacks, matched - attacks, int(composition.events.sum())]):
        col.metric(name, f"{count:,}")
    st.caption("The following totals, charts, and table use both traffic and prediction filters. "
               "Source labels are dataset ground truth; predicted classes are model outputs. Scores are uncalibrated estimates.")
    if not matched:
        st.info("No saved predictions match these filters.")
        return
    st.subheader("Predicted traffic distribution")
    st.plotly_chart(px.bar(composition, x="predicted_class", y="flows", color="predicted_class",
                          color_discrete_map=PREDICTION_COLORS, labels={"predicted_class": "Model prediction", "flows": "Flows"}), width="stretch")
    timeline = result["timeline"]
    st.subheader("Predicted attack frequency and security trends")
    st.caption(f"Counts per {interval} using the original traffic timestamps, not the time predictions were generated. "
               "Lines describe scored traffic only. Gaps have no recorded scored flows; they do not establish monitoring coverage.")
    if timeline.empty:
        st.info("Matching predictions have no recorded traffic timestamps.")
    else:
        freq = {"5 minutes": "5min", "15 minutes": "15min", "1 hour": "1h", "1 day": "1D"}[interval]
        grid = pd.date_range(timeline.time_bucket.min(), timeline.time_bucket.max(), freq=freq)
        wide = timeline.pivot(index="time_bucket", columns="predicted_class", values="flows").reindex(grid).fillna(0)
        wide.index.name = "time_bucket"
        chart = wide.reset_index().melt(id_vars="time_bucket", var_name="predicted_class", value_name="flows")
        st.plotly_chart(px.line(chart, x="time_bucket", y="flows", color="predicted_class", markers=True,
                               color_discrete_map=PREDICTION_COLORS, labels={"time_bucket": "Recorded traffic time", "flows": "Predicted flows"}), width="stretch")
    st.subheader("Attack score distribution")
    scores = result["scores"].copy()
    scores["score_range"] = scores.score_bin.map(lambda value: "1.0" if value == 10 else f"{value / 10:.1f}–{(value + 1) / 10:.1f}")
    st.caption("Ranges include their lower bound and exclude their upper bound. A score of 1.0 has its own bin.")
    st.plotly_chart(px.bar(scores, x="score_range", y="flows", color="predicted_class", barmode="group",
                          color_discrete_map=PREDICTION_COLORS, labels={"score_range": "Estimated attack score", "flows": "Flows"}), width="stretch")
    st.subheader("Connections and saved predictions")
    st.caption(f"Page {options['page']} of {max(1, (matched + 99) // 100)} · 100 rows per page, sorted by score. "
               "Search runs over all matching saved predictions; CSV downloads contain the displayed page only.")
    rows = result["rows"]
    if rows.empty:
        st.info("This page is beyond the matching records. Set a lower page number and load again.")
        return
    table = rows.drop(columns="explanation").copy()
    table["protocol"] = table.protocol.map(protocol_name)
    export_table(table, "zeng_security_predictions_page.csv")
    with st.expander("Inspect an individual prediction / alert", expanded=False):
        selected = st.selectbox("Prediction on this page", rows.prediction_id.tolist(),
                                format_func=lambda value: f"Prediction {value} · flow {rows.loc[rows.prediction_id == value, 'flow_id'].iloc[0]}")
        row = rows.loc[rows.prediction_id == selected].iloc[0]
        st.write(f"**{row.source_ip}:{row.source_port} → {row.destination_ip}:{row.destination_port}**")
        st.write(f"Prediction: **{row.predicted_class}** · attack score: **{row.attack_probability:.2%}** · "
                 f"event severity: **{row.severity or 'No event'}** · status: **{row.event_status or 'No event'}**")
        explanation = row.explanation if isinstance(row.explanation, dict) else {}
        rules = explanation_table(explanation)
        st.caption("These are the feature comparisons the tree followed, in source feature units. "
                   "All conditions on the path apply together; they explain the model decision, not the cause of an attack.")
        if rules.empty:
            st.info("No decision-path rules were stored for this prediction (the model may have a single leaf).")
        else:
            st.dataframe(rules, hide_index=True, width="stretch")
        st.caption(f"Data split: {explanation.get('data_split', 'Unknown')} · "
                   f"Training records in reached leaf: {explanation.get('leaf_training_samples', 'Unknown')} · "
                   f"Missing features: {explanation.get('missing_feature_count', 'Unknown')}")
        st.caption("Current alert policy: ATTACK at score ≥ 0.5; MEDIUM severity below 0.8, HIGH at ≥ 0.8. "
                   "These are review priorities, not verified incident severity. Event status is shown read-only.")


def render_security(settings, traffic_filters):
    st.subheader("Security predictions")
    st.caption("Inspect saved model predictions and linked review events. Apply sidebar traffic filters first, "
               "then load this view. This page does not run or retrain the classifier.")
    target = (settings["host"], settings["port"], settings["dbname"], settings.get("user"))
    if st.button("Load / refresh prediction models"):
        try:
            st.session_state["security_models"] = (target, load_security_models(settings))
            st.session_state.pop("security_result", None)
        except psycopg.Error as error:
            st.error("Could not load prediction models.")
            st.code(f"{error.sqlstate}: {error.diag.message_primary or 'Connection failed'}")
            return
    saved_models = st.session_state.get("security_models")
    if not saved_models or saved_models[0] != target:
        st.info("Click Load / refresh prediction models to begin.")
        return
    models = saved_models[1]
    if not models:
        st.info("No saved predictions yet. Run intrusion_detection.py predict with --save, then refresh models.")
        return
    with st.form("security_filters"):
        model = st.selectbox("Model version", [row[0] for row in models])
        classes = st.multiselect("Predicted class", ["BENIGN", "ATTACK"])
        score = st.slider("Minimum estimated attack score", 0.0, 1.0, 0.0, 0.05)
        severities = st.multiselect("Event severity", ["LOW", "MEDIUM", "HIGH"])
        statuses = st.multiselect("Event status", ["NEW", "REVIEWED", "DISMISSED"])
        search = st.text_input("Search saved predictions (flow ID, IP, port, protocol number, source label)")
        page = st.number_input("Prediction table page", min_value=1, value=1, step=1)
        st.caption("Empty selections include all. Selecting an event severity or status excludes predictions without events.")
        submit = st.form_submit_button("Load security results")
    options = dict(model=model, minimum_score=score, classes=classes, severities=severities, statuses=statuses, search=search, page=int(page))
    signature = (target, repr(traffic_filters), repr(options))
    if submit:
        st.session_state.pop("security_result", None)
        try:
            with st.spinner("Loading security summaries and prediction records..."):
                result = load_security(settings, traffic_filters, options)
            st.session_state["security_result"] = (signature, result)
        except psycopg.Error as error:
            st.error("Could not load security results.")
            st.code(f"{error.sqlstate}: {error.diag.message_primary or 'Database connection failed'}")
            return
    saved = st.session_state.get("security_result")
    if not saved or saved[0] != signature:
        st.info("Load security results for the selected model and applied filters.")
        return
    render_security_results(saved[1], options, traffic_filters["interval"])


def render_record_browser(settings, traffic_filters):
    st.subheader("Search individual network records")
    st.caption("Search across the database using applied sidebar traffic filters, including flows without predictions. "
               "100 records are shown per page.")
    with st.form("record_browser"):
        search = st.text_input("Search traffic (flow ID, IP, port, protocol number, source label)")
        page = st.number_input("Network records page", min_value=1, value=1, step=1)
        submit = st.form_submit_button("Search network records")
    signature = (settings["host"], settings["port"], settings["dbname"], repr(traffic_filters), search, page)
    if submit:
        st.session_state.pop("record_results", None)
        where, params = build_where(traffic_filters)
        if search.strip():
            where += (" AND " if where else " WHERE ") + "STRPOS(LOWER(CONCAT_WS(' ', id::text, source_ip::text, destination_ip::text, source_port::text, destination_port::text, protocol::text, original_label)), LOWER(%s)) > 0"
            params.append(search.strip())
        try:
            with connect_database(settings) as connection, connection.cursor() as cursor:
                cursor.execute("SELECT COUNT(*) FROM network_flows" + where, params)
                count = int(cursor.fetchone()[0])
                cursor.execute("SELECT id, observed_at, source_ip::text, source_port, destination_ip::text, destination_port, protocol, original_label FROM network_flows"
                               + where + " ORDER BY id LIMIT 100 OFFSET %s", [*params, (int(page) - 1) * 100])
                frame = pd.DataFrame(cursor.fetchall(), columns=["flow_id", "observed_at", "source_ip", "source_port", "destination_ip", "destination_port", "protocol", "source_label"])
            st.session_state["record_results"] = (signature, count, frame)
        except psycopg.Error as error:
            st.error("Network record search failed.")
            st.code(f"{error.sqlstate}: {error.diag.message_primary or 'Connection failed'}")
            return
    saved = st.session_state.get("record_results")
    if saved and saved[0] == signature:
        st.caption(f"{saved[1]:,} matching records · page {int(page)} of {max(1, (saved[1]+99)//100)}. CSV includes this page only.")
        export_table(saved[2], "zeng_network_records_page.csv")


PAGE_DESCRIPTIONS = {
    "Overview": "Traffic composition and dataset-label summaries.",
    "Traffic explorer": "Protocols, connection patterns, recorded-time trends and individual flows.",
    "Feature explorer": "Inspect statistical measurements across the selected traffic.",
    "Security predictions": "Saved model outputs, review priorities and individual decision rules.",
    "Model evaluation": "Full held-out test performance and false-positive / false-negative analysis.",
}


def apply_design():
    st.markdown("""<style>
      .stMainBlockContainer {max-width:1480px;padding-top:2rem;padding-bottom:3rem;}
      h1 {font-size:2.2rem !important;letter-spacing:-.04em;font-weight:720 !important;}
      h2,h3 {letter-spacing:-.025em;}
      [data-testid="stMetric"] {border:1px solid rgba(140,160,180,.20);border-radius:12px;padding:18px 20px;}
      [data-testid="stMetricLabel"] {font-size:.87rem;font-weight:500;}
      [data-testid="stMetricValue"] {font-size:1.9rem;font-variant-numeric:tabular-nums;}
      [data-testid="stForm"] {border-radius:12px;}
      [data-testid="stSidebar"] h2 {font-size:1.1rem;}
      [data-testid="stSidebar"] [role="radiogroup"] {gap:8px;}
      [data-testid="stSidebar"] [role="radiogroup"] label {padding:6px 0;}
      [data-testid="stDataFrame"] {border-radius:10px;overflow:hidden;}
      [data-testid="stExpander"] {border-radius:10px;}
    </style>""", unsafe_allow_html=True)


def render_evaluation_results(result):
    metadata, metrics = result["metadata"], result["metrics"]
    frame, labels = result["frame"], result["labels"]
    batch_evaluation = metadata.get("evaluation_kind") == "new_import_batches"
    population = "new-import evaluation flows" if batch_evaluation else "held-out test flows"
    st.caption(f"Model {metadata.get('model_version', 'Unknown')} · {len(frame):,} {population} · threshold {metadata['threshold']:g}")
    if batch_evaluation:
        names = ", ".join(f"{item['batch_id']}: {item['source_file']}" for item in metadata.get("source_imports", []))
        st.caption(f"Evaluated imports: {names}. Model unchanged; these row IDs were outside its saved training/test sample. "
                   "Related traffic or duplicate feature vectors may still overlap. Attack scores are uncalibrated.")
    else:
        st.caption("Within-dataset evaluation. Attack scores are uncalibrated; performance on another network has not been established.")
    columns = st.columns(4)
    for col, name, key in zip(columns, ["Accuracy", "Attack precision", "Attack recall", "F1-score"], ["accuracy", "precision", "recall", "f1"]):
        col.metric(name, f"{metrics[key]:.2%}")
    st.caption(f"Training: {int(metadata['train_flows']):,} flows · "
               f"Majority-class baseline accuracy: {metrics['majority_baseline_accuracy']:.2%}. "
               "These metrics use the complete loaded evaluation, regardless of traffic or error-table filters.")
    performance, errors_tab = st.tabs(["Performance", "Error analysis"])
    with performance:
        left, right = st.columns([1.25, 1])
        with left:
            st.subheader("Confusion matrix")
            mode = st.radio("Matrix display", ["Counts", "Row percentages"], horizontal=True)
            matrix = pd.DataFrame(metrics["confusion_matrix"]).to_numpy()
            row_percent = matrix / matrix.sum(axis=1, keepdims=True) * 100
            text = [[f"{matrix[i,j]:,}" if mode == "Counts" else f"{row_percent[i,j]:.2f}%" for j in range(2)] for i in range(2)]
            fig = go.Figure(go.Heatmap(z=matrix if mode == "Counts" else row_percent,
                     x=["Predicted BENIGN", "Predicted ATTACK"], y=["Actual BENIGN", "Actual ATTACK"],
                     text=text, texttemplate="%{text}", colorscale="Blues", showscale=False,
                     hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>"))
            fig.update_layout(height=350, margin=dict(t=20,b=20,l=10,r=10), yaxis_autorange="reversed")
            st.plotly_chart(fig, width="stretch")
        with right:
            st.subheader("Where the model makes mistakes")
            cols = st.columns(2)
            cols[0].metric("False positives", f"{metrics['false_positive']:,}")
            cols[1].metric("False negatives", f"{metrics['false_negative']:,}")
            st.write(f"**{metrics['false_positive_rate']:.2%}** of benign test flows were flagged as attacks.")
            st.write(f"**{metrics['false_negative_rate']:.2%}** of attack test flows were missed.")
            st.caption("False positives create unnecessary review work. False negatives fail to raise an attack alert.")
        with st.expander("Additional metrics and evaluation setup"):
            supplementary = pd.DataFrame([(name, metrics[key]) for name, key in [
                ("Balanced accuracy", "balanced_accuracy"), ("ROC AUC", "roc_auc"),
                ("Average precision", "average_precision"), ("Brier score", "brier_score")]], columns=["Metric", "Value"])
            st.dataframe(supplementary, hide_index=True, width="stretch")
            st.write(f"Split: {metadata.get('split', 'Not recorded')}")
            st.write(f"Seed: {metadata.get('random_seed', 'Not recorded')} · Sample fraction: {metadata.get('sample_fraction', 'Not recorded')}")
            st.caption("Brier score measures squared probability error (lower is better). It does not by itself establish calibration.")
        st.subheader("Attack detection by source label")
        attack_labels = labels.loc[labels.source_label.str.strip().str.upper() != "BENIGN"].copy()
        tested = attack_labels.loc[attack_labels.test_flows > 0].sort_values("correct_rate")
        if not tested.empty:
            tested["detection_percent"] = tested.correct_rate * 100
            tested["Result"] = tested.support
            fig = px.bar(tested, x="detection_percent", y="source_label", orientation="h", color="Result",
                         color_discrete_map={"Tested": COLORS["Benign"], "Small sample (<20)": "#E6B75A"},
                         hover_data=["test_flows", "false_negative"],
                         labels={"detection_percent": "Detected as ATTACK (%)", "source_label": ""})
            fig.update_layout(height=max(340, 28*len(tested)+90), xaxis_range=[0,100], legend_orientation="h")
            st.plotly_chart(fig, width="stretch")
        st.caption("This is binary attack detection grouped by the original label, not multiclass classification. "
                   "Zero test support means not measured; rates based on very few flows are uncertain.")
        unseen = attack_labels.loc[attack_labels.test_flows == 0, "source_label"].tolist()
        if unseen:
            st.info("No evaluation examples: " + ", ".join(unseen))
        if not tested.empty:
            missed_all = tested.loc[tested.correct_rate == 0, "source_label"].tolist()
            if missed_all:
                st.warning("No tested flows were detected for: " + ", ".join(missed_all))
        display = labels.rename(columns={"source_label": "Source label", "test_flows": "Test flows", "correct": "Correct",
                                        "false_positive": "False positives", "false_negative": "False negatives",
                                        "correct_rate": "Correct rate", "support": "Evidence"})
        st.dataframe(display[["Source label", "Test flows", "Correct", "False positives", "False negatives", "Correct rate", "Evidence"]],
                     hide_index=True, width="stretch", column_config={"Correct rate": st.column_config.ProgressColumn("Correct rate", min_value=0., max_value=1., format="%.3f")})
        st.download_button("Download per-label results", labels.to_csv(index=False).encode('utf-8-sig'),
                           file_name="per_label_evaluation.csv", mime="text/csv")
    with errors_tab:
        all_errors = frame.loc[frame.outcome.isin(["FP", "FN"])].copy()
        st.subheader("False positives and false negatives")
        st.caption(f"{len(all_errors):,} errors from the complete loaded evaluation. Filters below affect the error table only.")
        if all_errors.empty:
            st.success("No errors occurred in this evaluation.")
            return
        col1,col2 = st.columns(2)
        kind = col1.selectbox("Error type", ["All errors", "False positives", "False negatives"])
        selected_labels = col2.multiselect("Original labels", sorted(all_errors.source_label.unique()))
        search = st.text_input("Search test flow ID")
        view = all_errors
        if kind != "All errors":
            view = view.loc[view.outcome == ("FP" if kind == "False positives" else "FN")]
        if selected_labels:
            view = view.loc[view.source_label.isin(selected_labels)]
        if search.strip():
            view = view.loc[view.network_flow_id.astype(str).str.contains(search.strip(), regex=False)]
        sort_mode = st.selectbox("Order errors", ["Most confident mistakes", "Flow ID"])
        view = view.copy()
        view["mistake_confidence"] = view.attack_probability.where(view.outcome == "FP", 1-view.attack_probability)
        view = view.sort_values(["mistake_confidence", "network_flow_id"], ascending=[False, True]) if sort_mode == "Most confident mistakes" else view.sort_values("network_flow_id")
        pages = max(1, (len(view)+99)//100)
        page = st.number_input("Error table page", min_value=1, value=1, step=1)
        st.caption(f"{len(view):,} matching errors · page {page} of {pages}. Scores near 1 for false positives, or near 0 for missed attacks, indicate confident mistakes.")
        visible = view.iloc[(int(page)-1)*100:int(page)*100].drop(columns="mistake_confidence")
        st.dataframe(visible, hide_index=True, width="stretch")
        if int(page) > pages:
            st.info("Choose a lower page number to see matching records.")
        st.download_button("Download all matching errors", view.drop(columns="mistake_confidence").to_csv(index=False).encode('utf-8-sig'),
                           file_name="filtered_test_errors.csv", mime="text/csv")
        st.download_button("Download evaluation metrics", json.dumps({"model_version": metadata.get('model_version'), "metrics": metrics}, indent=2).encode(),
                           file_name="evaluation_metrics.json", mime="application/json")
        if st.checkbox("Inspect a decision path for an error", value=False):
            if visible.empty:
                st.info("No errors on this page to inspect.")
                return
            signature = (result["directory"], metadata.get("model_version"))
            cached = st.session_state.get("evaluation_paths")
            if not cached or cached[0] != signature:
                try:
                    details, notice = load_error_details(result["directory"], all_errors)
                    st.session_state["evaluation_paths"] = (signature, details, notice)
                except (ValueError, OSError, TypeError) as error:
                    st.error(f"Could not read the optional error paths: {error}")
                    return
                cached = st.session_state["evaluation_paths"]
            if cached[2]:
                st.info(cached[2])
            flow_id = st.selectbox("Error on this page", visible.network_flow_id.tolist())
            detail = cached[1].get(int(flow_id))
            if detail is None:
                st.info("No matching saved decision path for this record. The test error and metrics remain available.")
            else:
                explanation = detail["explanation"]
                st.write(f"**{detail['actual_class']} → {detail['predicted_class']}** · attack score **{detail['attack_probability']:.2%}**")
                st.dataframe(explanation_table(explanation), hide_index=True, width="stretch")
                st.caption("These comparisons explain the model's decision, not a causal explanation of the traffic. Values use original feature units.")
                with st.expander("Connection context and stored explanation"):
                    st.json(detail)


def render_evaluation():
    with st.expander("Load a saved evaluation", expanded="evaluation_result" not in st.session_state):
        with st.form("evaluation_source"):
            path = st.text_input("Model results folder", value="models",
                                 help="Use models for the latest model's original test set, or enter a new-batch evaluation folder containing evaluation.json and test_predictions.csv.")
            submitted = st.form_submit_button("Load / refresh evaluation", type="primary")
    if submitted:
        st.session_state.pop("evaluation_result", None)
        st.session_state.pop("evaluation_paths", None)
        try:
            with st.spinner("Validating the full test set and calculating metrics..."):
                result = load_evaluation(path)
            st.session_state["evaluation_result"] = result
        except (ValueError, OSError, KeyError, TypeError) as error:
            st.error(f"Evaluation could not be loaded: {error}")
            return
    result = st.session_state.get("evaluation_result")
    if result is None:
        st.info("Load your existing model results to view the full evaluation here. A database connection is not required.")
        st.caption("Required files: evaluation.json and test_predictions.csv. Saved error paths are optional. No retraining is needed.")
        return
    render_evaluation_results(result)


def render_connection():
    current_connection = st.session_state.get("db_settings", {})
    with st.sidebar.expander("Database connection", expanded="db_settings" not in st.session_state):
        with st.form("database_connection"):
            host = st.text_input("Host", value=current_connection.get("host", "localhost"))
            port = st.number_input("Port", min_value=1, max_value=65535, value=current_connection.get("port", 5432))
            database = st.text_input("Database name", value=current_connection.get("dbname", "zeng_security"))
            username = st.text_input("Username", value=current_connection.get("user", "postgres"))
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Connect / refresh", type="primary")
    if submitted:
        for key in ["analytics_result", "filter_options", "db_settings", "applied_filters", "feature_result", "security_models", "security_result", "record_results"]:
            st.session_state.pop(key, None)
        settings = dict(host=host, port=int(port), dbname=database, user=username, password=password)
        try:
            with st.spinner("Reading database filters..."):
                options = load_filter_options(settings)
            st.session_state["db_settings"] = settings
            st.session_state["filter_options"] = options
        except psycopg.Error as error:
            st.error("Could not connect to the traffic database.")
            st.code(f"{error.sqlstate}: {error.diag.message_primary or 'Check connection details and server status'}")
    return st.session_state.get("db_settings")


def render_traffic_filters(options):
    imports, protocols, labels, bounds = options
    current = st.session_state.get("applied_filters", {})
    with st.sidebar.expander("Traffic filters", expanded=True):
        st.caption("Applies to traffic and saved predictions. Empty selections include all values.")
        with st.form("traffic_filters"):
            names = dict(zip(imports.batch_id, imports.source_file))
            batches = st.multiselect("Imported files", imports.batch_id.tolist(), default=current.get("batches", []), format_func=lambda x: f"{x}: {names[x]}")
            selected_protocols = st.multiselect("Protocols", protocols, default=current.get("protocols", []), format_func=protocol_name,
                help="ICMP uses 1. Dataset value 0 is retained as other/unclassified, not verified ICMP.")
            selected_labels = st.multiselect("Source labels", labels, default=current.get("labels", []))
            limit_port = st.checkbox("Filter destination port", value=current.get("port") is not None)
            destination_port = st.number_input("Destination port", 0, 65535, current["port"] if current.get("port") is not None else 443)
            limit_time = st.checkbox("Filter recorded time", value=current.get("start") is not None)
            minimum, maximum = bounds
            fallback = datetime(2017, 7, 3)
            start = st.text_input("Start (inclusive)", value=str(current.get("start") or minimum or fallback))
            end = st.text_input("End (exclusive)", value=str(current.get("end") or (maximum + pd.Timedelta(seconds=1) if maximum else fallback)))
            interval = st.selectbox("Time interval", list(INTERVALS), index=list(INTERVALS).index(current.get("interval", "1 hour")))
            apply = st.form_submit_button("Apply filters / refresh", type="primary")
    if apply or "applied_filters" not in st.session_state:
        try:
            start_value = datetime.fromisoformat(start) if limit_time else None
            end_value = datetime.fromisoformat(end) if limit_time else None
            if limit_time and (start_value.tzinfo is not None or end_value.tzinfo is not None or start_value >= end_value):
                raise ValueError()
        except ValueError:
            st.error("Enter valid timestamps (YYYY-MM-DD HH:MM:SS), with start before end and no time-zone offset.")
            return None
        st.session_state["applied_filters"] = dict(batches=batches, protocols=selected_protocols, labels=selected_labels,
                  port=int(destination_port) if limit_port else None, start=start_value, end=end_value, interval=interval)
        for key in ["analytics_result", "feature_result", "security_result", "record_results"]:
            st.session_state.pop(key, None)
    return st.session_state["applied_filters"]


def main():
    st.set_page_config(page_title="Z-ENG | Security Analytics", page_icon="Z", layout="wide")
    apply_design()
    with st.sidebar:
        st.title("Z-ENG")
        st.caption("NETWORK SECURITY ANALYTICS")
        page = st.radio("Workspace", list(PAGE_DESCRIPTIONS), key="workspace_page", label_visibility="collapsed")
        st.divider()
    st.caption("Z-ENG / " + page.upper())
    st.title(page)
    st.write(PAGE_DESCRIPTIONS[page])
    if page == "Model evaluation":
        st.sidebar.caption("Full held-out test set. Database traffic filters do not apply on this page.")
        render_evaluation()
        return
    settings = render_connection()
    if settings is None:
        st.info("Connect to PostgreSQL using the sidebar to explore traffic and saved predictions.")
        return
    applied = render_traffic_filters(st.session_state["filter_options"])
    if applied is None:
        return
    st.caption(f"Database: {settings['dbname']} on {settings['host']}:{settings['port']}")
    with st.expander("Active traffic scope"):
        st.write({k: str(v) for k,v in applied.items()})
    if page == "Security predictions":
        render_security(settings, applied)
        return
    if page == "Feature explorer":
        render_features(settings, applied)
        return
    if page == "Overview" or page == "Traffic explorer":
        if "analytics_result" not in st.session_state:
            try:
                with st.spinner("Calculating traffic summaries..."):
                    result = load_analytics(settings, applied)
                st.session_state["analytics_result"] = result
                st.session_state["loaded_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            except psycopg.Error as error:
                st.error("Traffic summaries could not be loaded. Try a narrower scope.")
                st.code(f"{error.sqlstate}: {error.diag.message_primary or 'Connection failed'}")
                return
        result = st.session_state["analytics_result"]
        st.caption(f"Last loaded {st.session_state['loaded_at']} · traffic charts describe dataset labels.")
        if page == "Overview":
            render_overview(result["labels"], st.session_state["filter_options"][0])
        else:
            connections, time, records = st.tabs(["Protocols & connections", "Time analysis", "Network records"])
            with connections:
                render_connections(result)
            with time:
                render_time(result, applied["interval"])
            with records:
                render_record_browser(settings, applied)


if __name__ == "__main__":
    main()
