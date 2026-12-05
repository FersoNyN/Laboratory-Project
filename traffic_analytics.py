#Using streamlit, pandas and plotly, where pandas handles the summary tables, plotly generates interactive charts, and streamlit displays the interface on the browser.
#To run: py -m streamlit run traffic_analytics.py

from datetime import datetime
from ipaddress import ip_address
import json
import plotly.graph_objects as go
from evaluation_data import load_evaluation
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
        lambda value: (
            "Unlabeled"
            if not value
            else ("Benign" if value.upper() == "BENIGN" else "Labeled attack")
        )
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
    st.caption(f"Benign share: {benign / total:.2%}")
    if unknown:
        st.warning(
            f"{unknown:,}. Flows have missing or empty labels. They are shown as "
            "unlabeled and are included in the total, but not counted as attacks."
        )

    composition_tab, labels_tab = st.tabs(
        ["Traffic composition", "Source labels & imports"]
    )
    with composition_tab:
        left, right = st.columns([1, 1.5])
        with left:
            st.subheader("Traffic composition")
            figure = px.pie(
                classes,
                names="traffic_class",
                values="flow_count",
                hole=0.68,
                color="traffic_class",
                color_discrete_map=COLORS,
            )
            figure.update_traces(
                textinfo="percent",
                textposition="outside",
                hovertemplate="%{label}<br>%{value:,.0f} flows<br>%{percent}<extra></extra>",
            )
            figure.update_layout(
                height=390,
                margin=dict(l=20, r=20, t=20, b=20),
                legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center"),
            )
            st.plotly_chart(figure, width="stretch")

        with right:
            st.subheader("Labeled attack categories")
            log_scale = st.checkbox("Use logarithmic count scale", value=False)
            attack_labels = labels.loc[
                labels["traffic_class"] == "Labeled attack"
            ].copy()
            if attack_labels.empty:
                st.info("There are no attack-labeled flows in this database.")
            else:
                attack_labels["display_label"] = attack_labels["original_label"].astype(
                    str
                )
                attack_labels = attack_labels.sort_values("flow_count")
                figure = px.bar(
                    attack_labels,
                    x="flow_count",
                    y="display_label",
                    orientation="h",
                    log_x=log_scale,
                    color_discrete_sequence=[COLORS["Labeled attack"]],
                    labels={"flow_count": "Flow records", "display_label": ""},
                )
                figure.update_traces(
                    hovertemplate="%{y}<br>%{x:,.0f} labeled flows<extra></extra>"
                )
                figure.update_layout(
                    height=max(390, 28 * len(attack_labels) + 80),
                    margin=dict(l=10, r=20, t=20, b=30),
                    yaxis=dict(
                        categoryorder="array",
                        categoryarray=attack_labels["display_label"].tolist(),
                    ),
                )
                st.plotly_chart(figure, width="stretch")

    with labels_tab:
        st.subheader("All source labels")
        table = labels[
            ["original_label", "traffic_class", "flow_count", "percentage"]
        ].copy()
        table["original_label"] = table["original_label"].map(
            lambda value: (
                "(missing or empty label)"
                if pd.isna(value) or not str(value).strip()
                else str(value)
            )
        )
        table.columns = [
            "Source label",
            "Traffic class",
            "Flows",
            "Share of all flows (%)",
        ]
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button(
            "Download All source labels (CSV)",
            table.to_csv(index=False).encode("utf-8-sig"),
            file_name="zeng_label_summary.csv",
            mime="text/csv",
        )

        with st.expander("Imported files and query details"):
            st.dataframe(imports, hide_index=True, width="stretch")


# Only these fixed expressions are used in SQL; filter values use parameters.
TRAFFIC_CLASS_SQL = """CASE
 WHEN original_label IS NULL OR BTRIM(original_label) = '' THEN 'Unlabeled'
 WHEN UPPER(BTRIM(original_label)) = 'BENIGN' THEN 'Benign'
 ELSE 'Labeled attack' END"""
INTERVALS = {
    "5 minutes": "5 minutes",
    "15 minutes": "15 minutes",
    "1 hour": "1 hour",
    "1 day": "1 day",
}
PROTOCOLS = {0: "Other / unclassified (0)", 1: "ICMP (1)", 6: "TCP (6)", 17: "UDP (17)"}


def connect_database(settings):
    connection = psycopg.connect(
        **settings,
        connect_timeout=10,
        application_name="zeng_traffic_analytics",
        options="-c statement_timeout=120000",
    )
    connection.read_only = True
    connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    return connection


def load_filter_options(settings):
    with connect_database(settings) as connection, connection.cursor() as cursor:
        cursor.execute(IMPORT_SUMMARY_SQL)
        imports = pd.DataFrame(
            cursor.fetchall(), columns=["batch_id", "source_file", "row_count"]
        )
        cursor.execute("SELECT DISTINCT protocol FROM network_flows ORDER BY protocol")
        protocols = [row[0] for row in cursor.fetchall() if row[0] is not None]
        cursor.execute(
            "SELECT DISTINCT original_label FROM network_flows ORDER BY original_label"
        )
        labels = [row[0] for row in cursor.fetchall() if row[0] is not None]
        cursor.execute("SELECT MIN(observed_at), MAX(observed_at) FROM network_flows")
        bounds = cursor.fetchone()
    return imports, protocols, labels, bounds


def build_where(filters):
    clauses, parameters = [], []
    for column, key in [
        ("import_batch_id", "batches"),
        ("protocol", "protocols"),
        ("original_label", "labels"),
    ]:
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
            + where
            + " GROUP BY original_label ORDER BY COUNT(*) DESC, original_label",
            ["original_label", "flow_count", "first_seen", "last_seen"],
        )
        labels = prepare_label_summary(labels.itertuples(index=False, name=None))
        protocols = query(
            f"SELECT protocol, {TRAFFIC_CLASS_SQL} AS traffic_class, COUNT(*) FROM network_flows"
            + where
            + " GROUP BY protocol, traffic_class ORDER BY COUNT(*) DESC",
            ["protocol", "traffic_class", "flow_count"],
        )
        ports = query(
            "SELECT protocol, destination_port, COUNT(*) AS flows, "
            f"COUNT(*) FILTER (WHERE ({TRAFFIC_CLASS_SQL}) = 'Labeled attack') AS attacks, "
            f"COUNT(*) FILTER (WHERE ({TRAFFIC_CLASS_SQL}) = 'Benign') AS benign "
            "FROM network_flows"
            + where
            + " GROUP BY protocol, destination_port ORDER BY flows DESC, protocol, destination_port LIMIT 20",
            [
                "protocol",
                "destination_port",
                "flow_count",
                "attack_count",
                "benign_count",
            ],
        )
        # Rank AFTER grouping all scoped patterns, independently for TCP and UDP.
        connections = query(
            "WITH patterns AS (SELECT source_ip::text, destination_ip::text, protocol, destination_port, "
            "COUNT(*) AS flow_count, "
            f"COUNT(*) FILTER (WHERE ({TRAFFIC_CLASS_SQL}) = 'Labeled attack') AS attack_count, "
            f"COUNT(*) FILTER (WHERE ({TRAFFIC_CLASS_SQL}) = 'Benign') AS benign_count "
            "FROM network_flows"
            + where
            + (" AND " if where else " WHERE ")
            + "protocol IN (6, 17) "
            "GROUP BY source_ip, destination_ip, protocol, destination_port "
            f"HAVING COUNT(*) FILTER (WHERE ({TRAFFIC_CLASS_SQL}) = 'Labeled attack') > 0), "
            "ranked AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY protocol "
            "ORDER BY attack_count DESC, flow_count DESC, source_ip, destination_ip, destination_port) AS rank "
            "FROM patterns) SELECT source_ip, destination_ip, protocol, destination_port, "
            "flow_count, attack_count, benign_count FROM ranked WHERE rank <= 10 ORDER BY protocol, rank",
            [
                "source_ip",
                "destination_ip",
                "protocol",
                "destination_port",
                "flow_count",
                "attack_count",
                "benign_count",
            ],
        )
        timeline = query(
            "SELECT date_bin(%s::interval, observed_at, TIMESTAMP '2000-01-01') AS time_bucket, "
            f"{TRAFFIC_CLASS_SQL} AS traffic_class, COUNT(*) FROM network_flows"
            + where
            + (" AND " if where else " WHERE ")
            + "observed_at IS NOT NULL "
            "GROUP BY time_bucket, traffic_class ORDER BY time_bucket, traffic_class",
            ["time_bucket", "traffic_class", "flow_count"],
            [INTERVALS[filters["interval"]]],
        )
        # Separate categories retain the original dataset attack names.
        attack_timeline = query(
            "SELECT date_bin(%s::interval, observed_at, TIMESTAMP '2000-01-01') AS time_bucket, "
            "original_label, COUNT(*) FROM network_flows"
            + where
            + (" AND " if where else " WHERE ")
            + f"observed_at IS NOT NULL AND ({TRAFFIC_CLASS_SQL}) = 'Labeled attack' "
            "GROUP BY time_bucket, original_label ORDER BY time_bucket, original_label",
            ["time_bucket", "original_label", "flow_count"],
            [INTERVALS[filters["interval"]]],
        )
    return dict(
        labels=labels,
        protocols=protocols,
        ports=ports,
        connections=connections,
        timeline=timeline,
        attack_timeline=attack_timeline,
    )


def protocol_name(value):
    return (
        "Unknown"
        if pd.isna(value)
        else PROTOCOLS.get(int(value), f"Protocol {int(value)}")
    )


def traffic_count_chart(frame, label):
    """Stack disjoint classes so bar length equals total flows, not total + attacks."""
    figure = go.Figure()
    unknown = frame.flow_count - frame.attack_count - frame.benign_count
    values = [("Benign", frame.benign_count), ("Labeled attack", frame.attack_count)]
    if unknown.sum():
        values.append(("Unlabeled", unknown))
    for name, counts in values:
        figure.add_bar(
            y=frame[label],
            x=counts,
            name=name,
            orientation="h",
            marker_color=COLORS[name],
            customdata=frame[["flow_count"]].to_numpy(),
            hovertemplate="%{y}<br>"
            + name
            + ": %{x:,}<br>Total: %{customdata[0]:,}<extra></extra>",
        )
    figure.update_layout(
        barmode="stack",
        height=max(370, len(frame) * 32 + 110),
        xaxis_title="Flows",
        yaxis_title="",
        yaxis_autorange="reversed",
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=10, r=25, t=35, b=30),
    )
    return figure


def endpoint_label(source, destination, port):
    def host(value):
        text = str(value) if pd.notna(value) else "Unknown"
        return text.removesuffix("/32").removesuffix("/128")

    port_text = str(int(port)) if pd.notna(port) else "unknown"
    return f"{host(source)} → {host(destination)} · port {port_text}"


def render_connections(result, section):
    if section == "Protocols":
        st.subheader("Traffic by protocol")
        protocols = result["protocols"].copy()
        if protocols.empty:
            st.info("No flows match the applied filters.")
            return
        protocols["protocol_name"] = protocols.protocol.map(protocol_name)
        fig = px.bar(
            protocols,
            x="protocol_name",
            y="flow_count",
            color="traffic_class",
            color_discrete_map=COLORS,
            labels={
                "protocol_name": "Protocol",
                "flow_count": "Flows",
                "traffic_class": "Traffic class",
            },
        )
        st.plotly_chart(fig, width="stretch")
    elif section == "Destination ports":
        st.subheader("Top 20 destination ports")
        ports = result["ports"].copy()
        if ports.empty:
            st.info("No destination ports match the applied filters.")
            return
        ports["connection_type"] = ports.apply(
            lambda row: f"{protocol_name(row.protocol)} / port {int(row.destination_port) if pd.notna(row.destination_port) else 'unknown'}",
            axis=1,
        )
        st.caption(
            "Green and red segments show dataset-labeled benign and attack flows; the full bar is the total."
        )
        st.plotly_chart(traffic_count_chart(ports, "connection_type"), width="stretch")
    else:
        st.subheader("Top communication patterns with labeled attacks")
        st.caption(
            "Top 10 per protocol, ranked by labeled attack count. Source ports are combined."
        )
        tcp, udp = st.tabs(["TCP (6)", "UDP (17)"])
        for tab, protocol in [(tcp, 6), (udp, 17)]:
            with tab:
                frame = (
                    result["connections"]
                    .loc[result["connections"].protocol == protocol]
                    .copy()
                )
                if frame.empty:
                    st.info(
                        f"No {protocol_name(protocol)} communication patterns contain labeled attacks in this scope."
                    )
                    continue
                frame["connection"] = frame.apply(
                    lambda r: endpoint_label(
                        r.source_ip, r.destination_ip, r.destination_port
                    ),
                    axis=1,
                )
                st.plotly_chart(
                    traffic_count_chart(frame, "connection"),
                    width="stretch",
                    key=f"traffic_patterns_{protocol}",
                )


def render_time(result, interval):
    st.caption(f"Counts per {interval}, using recorded traffic timestamps.")
    timeline = result["timeline"]
    if timeline.empty:
        st.info("No timestamped flows match the applied filters.")
        return
    classes, categories = st.tabs(["Traffic classes", "Attack categories"])
    for tab, frame, category, title in [
        (
            classes,
            timeline,
            "traffic_class",
            "Benign and labeled attack traffic over time",
        ),
        (
            categories,
            result["attack_timeline"],
            "original_label",
            "Labeled attack categories over time",
        ),
    ]:
        with tab:
            st.subheader(title)
            if frame.empty:
                st.info("No labeled attacks in the selected traffic.")
                continue
            grid = pd.date_range(
                timeline.time_bucket.min(),
                timeline.time_bucket.max(),
                freq={
                    "5 minutes": "5min",
                    "15 minutes": "15min",
                    "1 hour": "1h",
                    "1 day": "1D",
                }[interval],
            )
            wide = (
                frame.pivot(index="time_bucket", columns=category, values="flow_count")
                .reindex(grid)
                .fillna(0)
            )
            wide.index.name = "time_bucket"
            chart = wide.reset_index().melt(
                id_vars="time_bucket", var_name=category, value_name="flow_count"
            )
            if category == "traffic_class":
                fig = px.bar(
                    chart,
                    x="time_bucket",
                    y="flow_count",
                    color=category,
                    barmode="group",
                    color_discrete_map=COLORS,
                    labels={
                        "time_bucket": "Recorded time",
                        "flow_count": "Flows",
                        "traffic_class": "Traffic class",
                    },
                )
            else:
                fig = px.line(
                    chart,
                    x="time_bucket",
                    y="flow_count",
                    color=category,
                    labels={
                        "time_bucket": "Recorded time",
                        "flow_count": "Flows",
                        "original_label": "Source label",
                    },
                )
            st.plotly_chart(fig, width="stretch")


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
        cursor.execute(
            base + FEATURE_AGGREGATES_SQL, [*parameters, INTERVALS[filters["interval"]]]
        )
        data = cursor.fetchone()[0]
    summary = pd.DataFrame(
        data["summary"],
        columns=[
            "original_label",
            "traffic_class",
            "selected_flows",
            "valid_flows",
            "excluded_flows",
            "mean",
            "q1",
            "median",
            "q3",
        ],
    )
    histogram = pd.DataFrame(
        data["histogram"], columns=["traffic_class", "bin", "upper", "flow_count"]
    )
    timeline = pd.DataFrame(
        data["timeline"],
        columns=["time_bucket", "traffic_class", "mean", "valid_flows"],
    )
    if not timeline.empty:
        timeline["time_bucket"] = pd.to_datetime(timeline["time_bucket"])
        timeline = timeline.sort_values(["time_bucket", "traffic_class"])
    return dict(summary=summary, histogram=histogram, timeline=timeline)


def show_feature_query_error(error):
    if error.sqlstate == "57014":
        st.error(
            "PostgreSQL canceled the feature calculation. If it reached the 120-second limit, "
            "use Quick preview or apply a narrower time range before retrying."
        )
    else:
        st.error(
            "PostgreSQL could not calculate the feature charts. See the database error below."
        )
    with st.expander("Database error details", expanded=True):
        st.write(f"SQLSTATE: {error.sqlstate or 'unavailable'}")
        st.code(
            error.diag.message_primary or "No server message was returned.",
            language=None,
        )


def render_feature_charts(result, feature, interval):
    title, unit, _ = FEATURES[feature]
    summary, histogram, timeline = (
        result[k].copy() for k in ["summary", "histogram", "timeline"]
    )
    if summary.empty:
        st.info("No flows match the applied filters.")
        return
    valid = int(summary.valid_flows.sum())
    excluded = int(summary.excluded_flows.sum())
    st.caption(
        f"{title} ({unit}) · {valid:,} valid flows · {excluded:,} excluded values. "
        "Missing, null, nonnumeric, negative, and values above 1e100 in source units are excluded; zeros are included."
    )
    if not valid:
        st.info("This feature has no usable values in the selected traffic.")
        return
    distribution, labels_tab, time_tab = st.tabs(
        ["Distribution", "By source label", "Over time"]
    )
    with distribution:
        st.subheader("Feature distribution by traffic class")
        st.caption(
            "Thirty shared bins on log10(1 + value) show both zeros and large values. "
            "Percentages are calculated within each traffic class, using valid values only."
        )
        # Include empty bins so each class uses the same continuous range.
        upper = float(histogram.upper.iloc[0])
        grid = pd.MultiIndex.from_product(
            [histogram.traffic_class.unique(), range(30)],
            names=["traffic_class", "bin"],
        )
        counts = (
            histogram.set_index(["traffic_class", "bin"])[["flow_count"]]
            .reindex(grid, fill_value=0)
            .reset_index()
        )
        counts["percentage"] = (
            counts.flow_count
            / counts.groupby("traffic_class").flow_count.transform("sum")
            * 100
        )
        counts["bin_midpoint"] = (counts["bin"] + 0.5) * upper / 30
        counts["lower_value"] = 10 ** (counts["bin"] * upper / 30) - 1
        counts["upper_value"] = 10 ** ((counts["bin"] + 1) * upper / 30) - 1
        figure = px.line(
            counts,
            x="bin_midpoint",
            y="percentage",
            color="traffic_class",
            markers=True,
            color_discrete_map=COLORS,
            hover_data=["flow_count", "lower_value", "upper_value"],
            labels={
                "bin_midpoint": f"log10(1 + {title} in {unit})",
                "percentage": "Valid flows within class (%)",
            },
        )
        st.plotly_chart(figure, width="stretch")
    with labels_tab:
        st.subheader("Median by source label")
        st.caption(
            "Compare typical flow values across labels. Hover to see the mean and middle 50% range (Q1–Q3)."
        )
        usable = summary.loc[summary.valid_flows > 0].copy()
        usable["source_label"] = usable.original_label.fillna(
            "(missing label)"
        ).replace(r"^\s*$", "(empty label)", regex=True)
        usable = usable.sort_values("median")
        figure = px.bar(
            usable,
            x="median",
            y="source_label",
            orientation="h",
            color="traffic_class",
            color_discrete_map=COLORS,
            hover_data=["mean", "q1", "q3", "valid_flows"],
            labels={"median": f"Median ({unit})", "source_label": "Source label"},
        )
        figure.update_layout(height=max(360, len(usable) * 28 + 90))
        st.plotly_chart(figure, width="stretch")
    with time_tab:
        st.subheader("Average feature value over time")
        st.caption(
            f"Mean per flow in each {interval} bucket, grouped by dataset traffic class. "
            "Missing timestamps are excluded; these are averages, not total traffic volume."
        )
        if timeline.empty:
            st.info("No valid timestamped feature values match the applied filters.")
        else:
            frequency = {
                "5 minutes": "5min",
                "15 minutes": "15min",
                "1 hour": "1h",
                "1 day": "1D",
            }[interval]
            times = pd.date_range(
                timeline.time_bucket.min(), timeline.time_bucket.max(), freq=frequency
            )
            index = pd.MultiIndex.from_product(
                [times, timeline.traffic_class.unique()],
                names=["time_bucket", "traffic_class"],
            )
            chart = (
                timeline.set_index(["time_bucket", "traffic_class"])
                .reindex(index)
                .reset_index()
            )
            # Missing averages stay NaN: they are not zero measurements.
            st.plotly_chart(
                px.line(
                    chart,
                    x="time_bucket",
                    y="mean",
                    color="traffic_class",
                    color_discrete_map=COLORS,
                    hover_data=["valid_flows"],
                    labels={"time_bucket": "Recorded time", "mean": f"Mean ({unit})"},
                ),
                width="stretch",
            )


def render_features(settings, filters):
    st.subheader("Explore stored traffic features")
    st.caption(
        "Charts read statistics from the JSONB features column and use the applied sidebar filters."
    )
    feature = st.selectbox(
        "Traffic feature",
        list(FEATURES),
        format_func=lambda key: f"{FEATURES[key][0]} ({FEATURES[key][1]})",
    )
    mode = st.radio(
        "Feature calculation scope",
        ["Quick preview (up to 100,000 matching flows)", "All matching flows"],
        help="Preview limits the selected records before extracting JSONB values. "
        "All matching flows calculates exact summaries for the applied filters.",
    )
    max_rows = 100_000 if mode.startswith("Quick preview") else None
    if max_rows:
        st.info(
            "Preview uses up to 100,000 matching records in database scan order. "
            "It is not a random or representative sample and may omit attack categories or time periods. "
            "Sidebar overview totals still cover all matching flows."
        )
    signature = (
        feature,
        repr(filters),
        max_rows,
        settings["host"],
        settings["port"],
        settings["dbname"],
        settings.get("user"),
    )
    if st.button("Calculate feature charts"):
        st.session_state.pop("feature_result", None)
        try:
            with st.spinner(
                "Extracting the selected feature once and calculating the charts..."
            ):
                result = load_feature_analytics(settings, filters, feature, max_rows)
            st.session_state["feature_result"] = (signature, result)
        except psycopg.Error as error:
            show_feature_query_error(error)
            return
    saved = st.session_state.get("feature_result")
    if not saved or saved[0] != signature:
        st.info(
            "Click Calculate feature charts for the selected feature, scope, and applied filters."
        )
        return
    count = int(saved[1]["summary"].selected_flows.sum())
    st.caption(
        f"Calculation scope: {mode} · {count:,} records used before excluding unavailable measurements."
    )
    render_feature_charts(saved[1], feature, filters["interval"])


PREDICTION_COLORS = {"BENIGN": COLORS["Benign"], "ATTACK": COLORS["Labeled attack"]}


def load_security_models(settings):
    with connect_database(settings) as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT model_version, COUNT(*), MAX(predicted_at) FROM prediction_results "
            "GROUP BY model_version ORDER BY MAX(predicted_at) DESC, model_version"
        )
        return cursor.fetchall()


def security_where(options):
    clauses = ["p.model_version = %s", "p.attack_probability >= %s"]
    parameters = [options["model"], options["minimum_score"]]
    for column, key in [
        ("p.predicted_class", "classes"),
        ("e.severity", "severities"),
        ("e.status", "statuses"),
    ]:
        if options[key]:
            clauses.append(column + " = ANY(%s)")
            parameters.append(options[key])
    value = options["search"].strip()
    if value:
        field = options.get("search_field", "All fields")
        columns = {
            "Flow ID": "f.id",
            "Protocol": "f.protocol",
            "Source port": "f.source_port",
            "Destination port": "f.destination_port",
        }
        if field in columns or field == "Either port":
            try:
                number = int(value)
            except ValueError:
                raise ValueError(f"{field} requires an integer.") from None
            limit = 255 if field == "Protocol" else 65535
            if field == "Flow ID":
                if not 1 <= number <= 9223372036854775807:
                    raise ValueError("Flow ID must be a positive PostgreSQL bigint.")
            elif not 0 <= number <= limit:
                raise ValueError(f"{field} must be between 0 and {limit}.")
            if field == "Either port":
                clauses.append("(f.source_port = %s OR f.destination_port = %s)")
                parameters.extend([number, number])
            else:
                clauses.append(columns[field] + " = %s")
                parameters.append(number)
        elif field in ["Source IP", "Destination IP", "Either IP"]:
            try:
                value = str(ip_address(value))
            except ValueError:
                raise ValueError("Enter one complete IPv4 or IPv6 address.") from None
            if field == "Either IP":
                clauses.append(
                    "(host(f.source_ip) = %s OR host(f.destination_ip) = %s)"
                )
                parameters.extend([value, value])
            else:
                column = "f.source_ip" if field == "Source IP" else "f.destination_ip"
                clauses.append("host(" + column + ") = %s")
                parameters.append(value)
        elif field == "Source label":
            clauses.append("LOWER(BTRIM(f.original_label)) = LOWER(%s)")
            parameters.append(value)
        else:
            clauses.append(
                "STRPOS(LOWER(CONCAT_WS(' ', f.id::text, f.source_ip::text, f.destination_ip::text, "
                "f.source_port::text, f.destination_port::text, f.protocol::text, f.original_label)), LOWER(%s)) > 0"
            )
            parameters.append(value)
    return " WHERE " + " AND ".join(clauses), parameters


def load_security(settings, traffic_filters, options):
    flow_where, flow_parameters = build_where(traffic_filters)
    scope = "WITH scoped AS (SELECT * FROM network_flows" + flow_where + ") "
    matched_where, matched_parameters = security_where(options)
    joined = (
        " FROM scoped f JOIN prediction_results p ON p.network_flow_id = f.id "
        "LEFT JOIN security_events e ON e.prediction_id = p.id "
    )
    with connect_database(settings) as connection, connection.cursor() as cursor:
        # Coverage is model-specific and deliberately excludes prediction-level filters.
        cursor.execute(
            scope
            + "SELECT COUNT(*) AS total_flows, COUNT(p.id) AS scored_flows FROM scoped f "
            "LEFT JOIN prediction_results p ON p.network_flow_id = f.id AND p.model_version = %s",
            [*flow_parameters, options["model"]],
        )
        total, scored = cursor.fetchone()
        cursor.execute(
            scope
            + "SELECT p.predicted_class, COUNT(*) AS flows, COUNT(e.id) AS events"
            + joined
            + matched_where
            + " GROUP BY p.predicted_class ORDER BY p.predicted_class",
            [*flow_parameters, *matched_parameters],
        )
        composition = pd.DataFrame(
            cursor.fetchall(), columns=["predicted_class", "flows", "events"]
        )
        cursor.execute(
            scope
            + "SELECT date_bin(%s::interval, f.observed_at, TIMESTAMP '2000-01-01') AS bucket, "
            "p.predicted_class, COUNT(*)"
            + joined
            + matched_where
            + " AND f.observed_at IS NOT NULL GROUP BY bucket, p.predicted_class ORDER BY bucket, p.predicted_class",
            [
                *flow_parameters,
                INTERVALS[traffic_filters["interval"]],
                *matched_parameters,
            ],
        )
        timeline = pd.DataFrame(
            cursor.fetchall(), columns=["time_bucket", "predicted_class", "flows"]
        )
        cursor.execute(
            scope + "SELECT FLOOR(p.attack_probability * 10)::int AS score_bin, "
            "p.predicted_class, COUNT(*)"
            + joined
            + matched_where
            + " GROUP BY score_bin, p.predicted_class ORDER BY score_bin, p.predicted_class",
            [*flow_parameters, *matched_parameters],
        )
        scores = pd.DataFrame(
            cursor.fetchall(), columns=["score_bin", "predicted_class", "flows"]
        )
        cursor.execute(
            scope
            + "SELECT f.protocol, CASE WHEN p.predicted_class = 'BENIGN' THEN 'Benign' "
            "WHEN e.severity IS NULL THEN 'Attack / no event' ELSE e.severity END AS risk, COUNT(*)"
            + joined
            + matched_where
            + " GROUP BY f.protocol, risk ORDER BY f.protocol, risk",
            [*flow_parameters, *matched_parameters],
        )
        risks = pd.DataFrame(cursor.fetchall(), columns=["protocol", "risk", "flows"])
        # Aggregate all matching attacks before choosing the top ten connections.
        # Fetch one stored path per pattern for a concise, optional hover explanation.
        cursor.execute(
            scope
            + ", matched AS MATERIALIZED (SELECT f.source_ip::text, f.destination_ip::text, "
            "f.destination_port, f.protocol, p.id, p.predicted_class, p.attack_probability, p.explanation"
            + joined
            + matched_where
            + "), patterns AS (SELECT source_ip, destination_ip, destination_port, protocol, "
            "COUNT(*) AS flows, MAX(attack_probability) AS maximum_score, MIN(id) AS example_id FROM matched "
            "WHERE predicted_class = 'ATTACK' GROUP BY source_ip, destination_ip, destination_port, protocol "
            "ORDER BY flows DESC, maximum_score DESC, source_ip, destination_ip, destination_port, protocol LIMIT 10) "
            "SELECT g.source_ip, g.destination_ip, g.destination_port, g.protocol, g.flows, g.maximum_score, "
            "m.explanation FROM patterns g JOIN matched m ON m.id = g.example_id "
            "ORDER BY g.flows DESC, g.maximum_score DESC, g.source_ip, g.destination_ip, g.destination_port, g.protocol",
            [*flow_parameters, *matched_parameters],
        )
        suspicious = pd.DataFrame(
            cursor.fetchall(),
            columns=[
                "source_ip",
                "destination_ip",
                "destination_port",
                "protocol",
                "flows",
                "maximum_score",
                "explanation",
            ],
        )
    return dict(
        total=int(total),
        scored=int(scored),
        composition=composition,
        timeline=timeline,
        scores=scores,
        risks=risks,
        suspicious=suspicious,
    )


RISK_COLORS = {
    "Benign": COLORS["Benign"],
    "LOW": "#6EA8FE",
    "MEDIUM": "#F0B44D",
    "HIGH": COLORS["Labeled attack"],
    "Attack / no event": "#A49BBF",
}


def concise_path(explanation):
    if not isinstance(explanation, dict):
        return "No stored decision path"
    rules = [r for r in explanation.get("rules", []) if isinstance(r, dict)]
    if not rules:
        return "No stored decision path"
    # All conditions apply together. Retain the full path in the hover explanation.
    return "<br>".join(
        f"{r.get('feature')} = {r.get('value'):.4g} {r.get('operator')} {r.get('threshold'):.4g}"
        for r in rules
        if isinstance(r.get("value"), (int, float))
        and isinstance(r.get("threshold"), (int, float))
    )


def render_security_results(result, options, interval):
    total, scored = result["total"], result["scored"]
    cols = st.columns(3)
    cols[0].metric("Traffic flows in scope", f"{total:,}")
    cols[1].metric("Scored by selected model", f"{scored:,}")
    cols[2].metric("Prediction coverage", f"{scored / total:.2%}" if total else "—")
    composition = result["composition"]
    matched = int(composition.flows.sum())
    attacks = int(
        composition.loc[composition.predicted_class == "ATTACK", "flows"].sum()
    )
    cols = st.columns(4)
    for col, name, count in zip(
        cols,
        [
            "Matching predictions",
            "Predicted attacks",
            "Predicted benign",
            "Linked review events",
        ],
        [matched, attacks, matched - attacks, int(composition.events.sum())],
    ):
        col.metric(name, f"{count:,}")
    if not matched:
        st.info("No saved predictions match these filters.")
        return
    distribution, trends, score_tab, risk_tab, connections = st.tabs(
        [
            "Distribution",
            "Security trends",
            "Attack scores",
            "Protocols & risk",
            "Suspicious connections",
        ]
    )
    with distribution:
        st.subheader("Predicted traffic distribution")
        figure = px.pie(
            composition,
            names="predicted_class",
            values="flows",
            hole=0.65,
            color="predicted_class",
            color_discrete_map=PREDICTION_COLORS,
        )
        figure.update_traces(textinfo="percent+value")
        st.plotly_chart(figure, width="stretch")
    with trends:
        st.subheader("Predicted attack frequency and security trends")
        st.caption(
            f"Counts per {interval} using the original traffic timestamps, not the time predictions were generated."
        )
        timeline = result["timeline"]
        if timeline.empty:
            st.info("Matching predictions have no recorded traffic timestamps.")
        else:
            freq = {
                "5 minutes": "5min",
                "15 minutes": "15min",
                "1 hour": "1h",
                "1 day": "1D",
            }[interval]
            grid = pd.date_range(
                timeline.time_bucket.min(), timeline.time_bucket.max(), freq=freq
            )
            wide = (
                timeline.pivot(
                    index="time_bucket", columns="predicted_class", values="flows"
                )
                .reindex(grid)
                .fillna(0)
            )
            wide.index.name = "time_bucket"
            chart = wide.reset_index().melt(
                id_vars="time_bucket", var_name="predicted_class", value_name="flows"
            )
            st.plotly_chart(
                px.line(
                    chart,
                    x="time_bucket",
                    y="flows",
                    color="predicted_class",
                    markers=True,
                    color_discrete_map=PREDICTION_COLORS,
                    labels={
                        "time_bucket": "Recorded traffic time",
                        "flows": "Predicted flows",
                        "predicted_class": "Prediction",
                    },
                ),
                width="stretch",
            )
    with score_tab:
        st.subheader("Attack score distribution")
        scores = result["scores"].copy()
        scores["score_range"] = scores.score_bin.map(
            lambda v: "1.0" if v == 10 else f"{v/10:.1f}–{(v+1)/10:.1f}"
        )
        order = [f"{v/10:.1f}–{(v+1)/10:.1f}" for v in range(10)] + ["1.0"]
        st.caption("Ranges include their lower bound and exclude their upper bound.")
        st.plotly_chart(
            px.bar(
                scores,
                x="score_range",
                y="flows",
                color="predicted_class",
                barmode="group",
                category_orders={"score_range": order},
                color_discrete_map=PREDICTION_COLORS,
                labels={
                    "score_range": "Estimated attack score",
                    "flows": "Flows",
                    "predicted_class": "Prediction",
                },
            ),
            width="stretch",
        )
    with risk_tab:
        st.subheader("Risk distribution by protocol")
        st.caption(
            "Current alert policy: ATTACK at score ≥ 0.5; MEDIUM severity below 0.8, HIGH at ≥ 0.8. These are review priorities, not verified incident severity."
        )
        risks = result["risks"]
        protocols = [6, 17] + [
            v for v in risks.protocol.drop_duplicates().tolist() if v not in [6, 17]
        ]
        columns = st.columns(2)
        for index, protocol in enumerate(protocols):
            with columns[index % 2]:
                st.write(f"**{protocol_name(protocol)}**")
                frame = risks.loc[
                    risks.protocol.eq(protocol)
                    | (risks.protocol.isna() if pd.isna(protocol) else False)
                ]
                if frame.empty:
                    st.info("No matching saved predictions for this protocol.")
                    continue
                fig = px.pie(
                    frame,
                    names="risk",
                    values="flows",
                    hole=0.65,
                    color="risk",
                    color_discrete_map=RISK_COLORS,
                )
                fig.update_traces(
                    textinfo="percent",
                    hovertemplate="%{label}<br>%{value:,} flows<br>%{percent}<extra></extra>",
                )
                fig.update_layout(
                    height=340,
                    legend=dict(orientation="h", y=-0.12),
                    margin=dict(t=10, b=30, l=10, r=10),
                )
                st.plotly_chart(fig, width="stretch", key=f"risk_protocol_{protocol}")
    with connections:
        st.subheader("Top suspicious connections")
        st.caption(
            "Top 10 by predicted attack count. Hover for the endpoints, highest score and one saved model decision path."
        )
        frame = result["suspicious"].copy()
        if frame.empty:
            st.info("No predicted attacks match these filters.")
        else:
            frame["connection"] = frame.apply(
                lambda r: f"{protocol_name(r.protocol)} · {endpoint_label(r.source_ip,r.destination_ip,r.destination_port)}",
                axis=1,
            )
            frame["example_path"] = frame.explanation.map(concise_path)
            figure = px.bar(
                frame,
                x="flows",
                y="connection",
                orientation="h",
                color_discrete_sequence=[COLORS["Labeled attack"]],
                custom_data=["maximum_score", "example_path"],
            )
            figure.update_traces(
                hovertemplate="%{y}<br>Predicted attacks: %{x:,}<br>Highest score: %{customdata[0]:.2%}<br><br>Example saved path (all conditions apply):<br>%{customdata[1]}<extra></extra>"
            )
            figure.update_layout(
                yaxis_autorange="reversed",
                xaxis_title="Predicted attack flows",
                yaxis_title="",
                height=max(370, len(frame) * 34 + 100),
            )
            st.plotly_chart(figure, width="stretch")


def render_security(settings, traffic_filters):
    st.subheader("Security predictions")
    st.caption(
        "View saved model predictions and linked review events. Apply sidebar traffic filters first, "
        "then load this view. This page does not run or retrain the classifier."
    )
    target = (
        settings["host"],
        settings["port"],
        settings["dbname"],
        settings.get("user"),
    )
    if st.button("Load / refresh prediction models"):
        try:
            st.session_state["security_models"] = (
                target,
                load_security_models(settings),
            )
            st.session_state.pop("security_result", None)
        except psycopg.Error as error:
            st.error("Could not load prediction models.")
            st.code(
                f"{error.sqlstate}: {error.diag.message_primary or 'Connection failed'}"
            )
            return
    saved_models = st.session_state.get("security_models")
    if not saved_models or saved_models[0] != target:
        st.info("Click Load / refresh prediction models to begin.")
        return
    models = saved_models[1]
    if not models:
        st.info(
            "No saved predictions yet. Run intrusion_detection.py predict with --save, then refresh models."
        )
        return
    with st.form("security_filters"):
        model = st.selectbox("Model version", [row[0] for row in models])
        classes = st.multiselect("Predicted class", ["BENIGN", "ATTACK"])
        score = st.slider("Minimum estimated attack score", 0.0, 1.0, 0.0, 0.05)
        severities = st.multiselect("Event severity", ["LOW", "MEDIUM", "HIGH"])
        statuses = st.multiselect("Event status", ["NEW", "REVIEWED", "DISMISSED"])
        search_field = st.selectbox(
            "Search field",
            [
                "All fields",
                "Flow ID",
                "Protocol",
                "Source port",
                "Destination port",
                "Either port",
                "Source IP",
                "Destination IP",
                "Either IP",
                "Source label",
            ],
        )
        search = st.text_input(
            "Search value",
            help="All fields searches partial text. A selected field matches an exact value; leave empty to include all.",
        )
        st.caption(
            "Empty selections include all. Selecting an event severity or status excludes predictions without events."
        )
        submit = st.form_submit_button("Load security results")
    options = dict(
        model=model,
        minimum_score=score,
        classes=classes,
        severities=severities,
        statuses=statuses,
        search=search,
        search_field=search_field,
    )
    signature = (target, repr(traffic_filters), repr(options))
    if submit:
        st.session_state.pop("security_result", None)
        try:
            with st.spinner("Loading security charts..."):
                result = load_security(settings, traffic_filters, options)
            st.session_state["security_result"] = (signature, result)
        except ValueError as error:
            st.error(str(error))
            return
        except psycopg.Error as error:
            st.error("Could not load security results.")
            st.code(
                f"{error.sqlstate}: {error.diag.message_primary or 'Database connection failed'}"
            )
            return
    saved = st.session_state.get("security_result")
    if not saved or saved[0] != signature:
        st.info("Load security results for the selected model and applied filters.")
        return
    render_security_results(saved[1], options, traffic_filters["interval"])


PAGE_DESCRIPTIONS = {
    "Overview": "Traffic composition and dataset-label summaries.",
    "Traffic explorer": "Protocols, connection patterns and recorded-time trends.",
    "Feature explorer": "Inspect statistical measurements across the selected traffic.",
    "Security predictions": "Model predictions, protocol risk and suspicious connections.",
    "Model evaluation": "Model performance, detection coverage and error patterns.",
}


PAGE_ACCENTS = {
    "Overview": "#37B89A",
    "Traffic explorer": "#5B9CF5",
    "Feature explorer": "#A88BEF",
    "Security predictions": "#EF8A70",
    "Model evaluation": "#58C5D8",
}


def apply_design(page):
    accent = PAGE_ACCENTS[page]
    st.markdown(
        f"""<style>
      .stApp {{background:radial-gradient(ellipse at 92% 0%, {accent}1c 0%, transparent 48%), #10151D;}}
      [data-testid="stSidebar"] {{background:linear-gradient(180deg,#1b2635,#131c28);border-right:1px solid {accent}35;}}
      [data-testid="stMetric"] {{border-top:3px solid {accent} !important;background:linear-gradient(145deg,{accent}12,#19222e) !important;}}
      [role="tab"][aria-selected="true"] {{color:{accent} !important;}}
      [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{background-color:{accent};}}
      h1 {{border-left:4px solid {accent};padding-left:16px !important;}}
    </style>""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """<style>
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
    </style>""",
        unsafe_allow_html=True,
    )


def render_evaluation_results(result):
    metadata, metrics = result["metadata"], result["metrics"]
    frame, labels = result["frame"], result["labels"]
    batch_evaluation = metadata.get("evaluation_kind") == "new_import_batches"
    population = (
        "new-import evaluation flows" if batch_evaluation else "held-out test flows"
    )
    st.caption(
        f"Model {metadata.get('model_version', 'Unknown')} · {len(frame):,} {population} · threshold {metadata['threshold']:g}"
    )
    if batch_evaluation:
        names = ", ".join(
            f"{item['batch_id']}: {item['source_file']}"
            for item in metadata.get("source_imports", [])
        )
        st.caption(
            f"Evaluated imports: {names}. Model unchanged; these row IDs were outside its saved training/test sample. "
            "Related traffic or duplicate feature vectors may still overlap. Attack scores are uncalibrated."
        )
    else:
        st.caption(
            "Within-dataset evaluation. Attack scores are uncalibrated; performance on another network has not been established."
        )
    columns = st.columns(4)
    for col, name, key in zip(
        columns,
        ["Accuracy", "Attack precision", "Attack recall", "F1-score"],
        ["accuracy", "precision", "recall", "f1"],
    ):
        col.metric(name, f"{metrics[key]:.2%}")
    st.caption(
        f"Training: {int(metadata['train_flows']):,} flows · "
        f"Majority-class baseline accuracy: {metrics['majority_baseline_accuracy']:.2%}. "
        "These metrics use the complete loaded evaluation."
    )
    performance, labels_tab, errors_tab = st.tabs(
        ["Performance", "Detection by label", "Error patterns"]
    )
    with performance:
        left, right = st.columns([1.25, 1])
        with left:
            st.subheader("Confusion matrix")
            mode = st.radio(
                "Matrix display", ["Counts", "Row percentages"], horizontal=True
            )
            matrix = pd.DataFrame(metrics["confusion_matrix"]).to_numpy()
            row_percent = matrix / matrix.sum(axis=1, keepdims=True) * 100
            text = [
                [
                    (
                        f"{matrix[i,j]:,}"
                        if mode == "Counts"
                        else f"{row_percent[i,j]:.2f}%"
                    )
                    for j in range(2)
                ]
                for i in range(2)
            ]
            fig = go.Figure(
                go.Heatmap(
                    z=matrix if mode == "Counts" else row_percent,
                    x=["Predicted BENIGN", "Predicted ATTACK"],
                    y=["Actual BENIGN", "Actual ATTACK"],
                    text=text,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                    hovertemplate="%{y}<br>%{x}<br>%{text}<extra></extra>",
                )
            )
            fig.update_layout(
                height=350,
                margin=dict(t=20, b=20, l=10, r=10),
                yaxis_autorange="reversed",
            )
            st.plotly_chart(fig, width="stretch")
        with right:
            st.subheader("Where the model makes mistakes")
            cols = st.columns(2)
            cols[0].metric("False positives", f"{metrics['false_positive']:,}")
            cols[1].metric("False negatives", f"{metrics['false_negative']:,}")
            st.write(
                f"**{metrics['false_positive_rate']:.2%}** of benign test flows were flagged as attacks."
            )
            st.write(
                f"**{metrics['false_negative_rate']:.2%}** of attack test flows were missed."
            )
            st.caption(
                "False positives create unnecessary review work. False negatives fail to raise an attack alert."
            )
        with st.expander("Additional metrics and evaluation setup"):
            supplementary = pd.DataFrame(
                [
                    (name, metrics[key])
                    for name, key in [
                        ("Balanced accuracy", "balanced_accuracy"),
                        ("ROC AUC", "roc_auc"),
                        ("Average precision", "average_precision"),
                        ("Brier score", "brier_score"),
                    ]
                ],
                columns=["Metric", "Value"],
            )
            st.dataframe(supplementary, hide_index=True, width="stretch")
            st.write(f"Split: {metadata.get('split', 'Not recorded')}")
            st.write(
                f"Seed: {metadata.get('random_seed', 'Not recorded')} · Sample fraction: {metadata.get('sample_fraction', 'Not recorded')}"
            )
            st.caption(
                "Brier score measures squared probability error (lower is better). It does not by itself establish calibration."
            )
    with labels_tab:
        st.subheader("Attack detection by source label")
        attack_labels = labels.loc[
            labels.source_label.str.strip().str.upper() != "BENIGN"
        ].copy()
        tested = attack_labels.loc[attack_labels.test_flows > 0].sort_values(
            "correct_rate"
        )
        if not tested.empty:
            tested["detection_percent"] = tested.correct_rate * 100
            tested["Result"] = tested.support
            fig = px.bar(
                tested,
                x="detection_percent",
                y="source_label",
                orientation="h",
                color="Result",
                color_discrete_map={
                    "Tested": COLORS["Benign"],
                    "Small sample (<20)": "#E6B75A",
                },
                hover_data=["test_flows", "false_negative"],
                labels={
                    "detection_percent": "Detected as ATTACK (%)",
                    "source_label": "",
                },
            )
            fig.update_layout(
                height=max(340, 28 * len(tested) + 90),
                xaxis_range=[0, 100],
                legend_orientation="h",
            )
            st.plotly_chart(fig, width="stretch")
        st.caption(
            "This is binary attack detection grouped by the original label, not multiclass classification. "
            "Zero test support means not measured; rates based on very few flows are uncertain."
        )
        unseen = attack_labels.loc[
            attack_labels.test_flows == 0, "source_label"
        ].tolist()
        if unseen:
            st.info("No evaluation examples: " + ", ".join(unseen))
        if not tested.empty:
            missed_all = tested.loc[tested.correct_rate == 0, "source_label"].tolist()
            if missed_all:
                st.warning(
                    "No tested flows were detected for: " + ", ".join(missed_all)
                )
        with st.expander("Per-label values and download"):
            display = labels.rename(
                columns={
                    "source_label": "Source label",
                    "test_flows": "Test flows",
                    "correct": "Correct",
                    "false_positive": "False positives",
                    "false_negative": "False negatives",
                    "correct_rate": "Correct rate",
                    "support": "Evidence",
                }
            )
            st.dataframe(
                display[
                    [
                        "Source label",
                        "Test flows",
                        "Correct",
                        "False positives",
                        "False negatives",
                        "Correct rate",
                        "Evidence",
                    ]
                ],
                hide_index=True,
                width="stretch",
                column_config={
                    "Correct rate": st.column_config.ProgressColumn(
                        "Correct rate", min_value=0.0, max_value=1.0, format="%.3f"
                    )
                },
            )
            st.download_button(
                "Download per-label results",
                labels.to_csv(index=False).encode("utf-8-sig"),
                file_name="per_label_evaluation.csv",
                mime="text/csv",
            )
    with errors_tab:
        st.subheader("Scores assigned to incorrect decisions")
        st.caption(
            "False positives have benign reference labels; false negatives have attack reference labels. Extreme wrong scores reveal confident mistakes."
        )
        mistakes = frame.loc[frame.outcome.isin(["FP", "FN"])].copy()
        if mistakes.empty:
            st.success("No errors occurred in this evaluation.")
        else:
            mistakes["Error type"] = mistakes.outcome.map(
                {"FP": "False positive", "FN": "False negative"}
            )
            counts = [int((mistakes.outcome == kind).sum()) for kind in ["FP", "FN"]]
            cols = st.columns(2)
            cols[0].metric(
                "False positives with score ≥ 0.9",
                f"{int(((mistakes.outcome=='FP') & (mistakes.attack_probability>=.9)).sum()):,}",
                help=f"Out of {counts[0]:,} false positives",
            )
            cols[1].metric(
                "False negatives with score ≤ 0.1",
                f"{int(((mistakes.outcome=='FN') & (mistakes.attack_probability<=.1)).sum()):,}",
                help=f"Out of {counts[1]:,} false negatives",
            )
            # Explicit bins include a score of exactly 1.0 in the final bin.
            mistakes["score_bin"] = (
                (mistakes.attack_probability * 20).astype(int).clip(upper=19)
            )
            index = pd.MultiIndex.from_product(
                [range(20), mistakes["Error type"].unique()],
                names=["score_bin", "Error type"],
            )
            buckets = (
                mistakes.groupby(["score_bin", "Error type"])
                .size()
                .reindex(index, fill_value=0)
                .rename("errors")
                .reset_index()
            )
            buckets["midpoint"] = (buckets.score_bin + 0.5) / 20
            buckets["score_range"] = buckets.score_bin.map(
                lambda n: f"{n/20:.2f}–{(n+1)/20:.2f}"
            )
            fig = px.bar(
                buckets,
                x="midpoint",
                y="errors",
                color="Error type",
                barmode="group",
                custom_data=["score_range"],
                color_discrete_map={
                    "False positive": "#F0B44D",
                    "False negative": COLORS["Labeled attack"],
                },
                labels={
                    "midpoint": "Estimated attack score",
                    "errors": "Incorrect predictions",
                },
            )
            fig.update_traces(
                hovertemplate="Score: %{customdata[0]}<br>Errors: %{y:,}<extra>%{fullData.name}</extra>"
            )
            fig.update_layout(
                xaxis_range=[0, 1],
                yaxis_title="Incorrect predictions",
                legend_orientation="h",
            )
            st.plotly_chart(fig, width="stretch")


def render_evaluation():
    with st.expander(
        "Load a saved evaluation", expanded="evaluation_result" not in st.session_state
    ):
        with st.form("evaluation_source"):
            path = st.text_input(
                "Model results folder",
                value="models",
                help="Use models for the latest model's original test set, or enter a new-batch evaluation folder containing evaluation.json and test_predictions.csv.",
            )
            submitted = st.form_submit_button(
                "Load / refresh evaluation", type="primary"
            )
    if submitted:
        st.session_state.pop("evaluation_result", None)
        try:
            with st.spinner("Validating the full test set and calculating metrics..."):
                result = load_evaluation(path)
            st.session_state["evaluation_result"] = result
        except (ValueError, OSError, KeyError, TypeError) as error:
            st.error(f"Evaluation could not be loaded: {error}")
            return
    result = st.session_state.get("evaluation_result")
    if result is None:
        st.info(
            "Load your existing model results to view the full evaluation here. A database connection is not required."
        )
        st.caption(
            "Required files: evaluation.json and test_predictions.csv. No retraining is needed."
        )
        return
    render_evaluation_results(result)


def render_connection():
    current_connection = st.session_state.get("db_settings", {})
    with st.sidebar.expander(
        "Database connection", expanded="db_settings" not in st.session_state
    ):
        with st.form("database_connection"):
            host = st.text_input(
                "Host", value=current_connection.get("host", "localhost")
            )
            port = st.number_input(
                "Port",
                min_value=1,
                max_value=65535,
                value=current_connection.get("port", 5432),
            )
            database = st.text_input(
                "Database name", value=current_connection.get("dbname", "zeng_security")
            )
            username = st.text_input(
                "Username", value=current_connection.get("user", "postgres")
            )
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Connect / refresh", type="primary")
    if submitted:
        for key in [
            "analytics_result",
            "filter_options",
            "db_settings",
            "applied_filters",
            "feature_result",
            "security_models",
            "security_result",
        ]:
            st.session_state.pop(key, None)
        settings = dict(
            host=host, port=int(port), dbname=database, user=username, password=password
        )
        try:
            with st.spinner("Reading database filters..."):
                options = load_filter_options(settings)
            st.session_state["db_settings"] = settings
            st.session_state["filter_options"] = options
        except psycopg.Error as error:
            st.error("Could not connect to the traffic database.")
            st.code(
                f"{error.sqlstate}: {error.diag.message_primary or 'Check connection details and server status'}"
            )
    return st.session_state.get("db_settings")


def render_traffic_filters(options):
    imports, protocols, labels, bounds = options
    current = st.session_state.get("applied_filters", {})
    with st.sidebar.expander("Traffic filters", expanded=True):
        st.caption(
            "Applies to traffic and saved predictions. Empty selections include all values."
        )
        with st.form("traffic_filters"):
            names = dict(zip(imports.batch_id, imports.source_file))
            batches = st.multiselect(
                "Imported files",
                imports.batch_id.tolist(),
                default=current.get("batches", []),
                format_func=lambda x: f"{x}: {names[x]}",
            )
            selected_protocols = st.multiselect(
                "Protocols",
                protocols,
                default=current.get("protocols", []),
                format_func=protocol_name,
                help="ICMP uses 1. Dataset value 0 is retained as other/unclassified, not verified ICMP.",
            )
            selected_labels = st.multiselect(
                "Source labels", labels, default=current.get("labels", [])
            )
            limit_port = st.checkbox(
                "Filter destination port", value=current.get("port") is not None
            )
            destination_port = st.number_input(
                "Destination port",
                0,
                65535,
                current["port"] if current.get("port") is not None else 443,
            )
            limit_time = st.checkbox(
                "Filter recorded time", value=current.get("start") is not None
            )
            minimum, maximum = bounds
            fallback = datetime(2017, 7, 3)
            start = st.text_input(
                "Start (inclusive)",
                value=str(current.get("start") or minimum or fallback),
            )
            end = st.text_input(
                "End (exclusive)",
                value=str(
                    current.get("end")
                    or (maximum + pd.Timedelta(seconds=1) if maximum else fallback)
                ),
            )
            interval = st.selectbox(
                "Time interval",
                list(INTERVALS),
                index=list(INTERVALS).index(current.get("interval", "1 hour")),
            )
            apply = st.form_submit_button("Apply filters / refresh", type="primary")
    if apply or "applied_filters" not in st.session_state:
        try:
            start_value = datetime.fromisoformat(start) if limit_time else None
            end_value = datetime.fromisoformat(end) if limit_time else None
            if limit_time and (
                start_value.tzinfo is not None
                or end_value.tzinfo is not None
                or start_value >= end_value
            ):
                raise ValueError()
        except ValueError:
            st.error(
                "Enter valid timestamps (YYYY-MM-DD HH:MM:SS), with start before end and no time-zone offset."
            )
            return None
        st.session_state["applied_filters"] = dict(
            batches=batches,
            protocols=selected_protocols,
            labels=selected_labels,
            port=int(destination_port) if limit_port else None,
            start=start_value,
            end=end_value,
            interval=interval,
        )
        for key in ["analytics_result", "feature_result", "security_result"]:
            st.session_state.pop(key, None)
    return st.session_state["applied_filters"]


def main():
    st.set_page_config(
        page_title="Z-ENG | Security Analytics", page_icon="Z", layout="wide"
    )
    with st.sidebar:
        st.title("Z-ENG")
        st.caption("NETWORK SECURITY ANALYTICS")
        page = st.radio(
            "Workspace",
            list(PAGE_DESCRIPTIONS),
            key="workspace_page",
            label_visibility="collapsed",
        )
        st.divider()
    apply_design(page)
    st.caption("Z-ENG / " + page.upper())
    st.title(page)
    st.write(PAGE_DESCRIPTIONS[page])
    if page == "Model evaluation":
        st.sidebar.caption(
            "Saved evaluation. Database traffic filters do not apply on this page."
        )
        render_evaluation()
        return
    settings = render_connection()
    if settings is None:
        st.info(
            "Connect to PostgreSQL using the sidebar to explore traffic and saved predictions."
        )
        return
    applied = render_traffic_filters(st.session_state["filter_options"])
    if applied is None:
        return
    st.caption(
        f"Database: {settings['dbname']} on {settings['host']}:{settings['port']}"
    )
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
                st.session_state["loaded_at"] = datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
            except psycopg.Error as error:
                st.error("Traffic summaries could not be loaded. Try a narrower scope.")
                st.code(
                    f"{error.sqlstate}: {error.diag.message_primary or 'Connection failed'}"
                )
                return
        result = st.session_state["analytics_result"]
        st.caption(
            f"Last loaded {st.session_state['loaded_at']} · traffic charts describe dataset labels."
        )
        if page == "Overview":
            render_overview(result["labels"], st.session_state["filter_options"][0])
        else:
            protocols_tab, ports_tab, connections_tab, time_tab = st.tabs(
                [
                    "Protocols",
                    "Destination ports",
                    "Communication patterns",
                    "Time analysis",
                ]
            )
            for tab, section in [
                (protocols_tab, "Protocols"),
                (ports_tab, "Destination ports"),
                (connections_tab, "Communication patterns"),
            ]:
                with tab:
                    render_connections(result, section)
            with time_tab:
                render_time(result, applied["interval"])


if __name__ == "__main__":
    main()
