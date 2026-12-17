// Copyright The Prometheus Authors
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Cross-protocol parity tests verifying OTAP and Remote Write 2.0 normalize identical
//! metric streams into identical canonical Arrow rows, `series_id`s, and `STALE_NAN` bits.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float64Type, TimestampMillisecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow_array::{
    Array, ArrayRef, DictionaryArray, Float64Array, RecordBatch, StringArray, StringViewArray,
    StructArray, TimestampNanosecondArray, UInt8Array, UInt16Array, UInt32Array,
};
use arrow_schema::{DataType, Field, Fields, Schema, TimeUnit};
use prometheus_ingest::{
    DATA_POINT_FLAG_NO_RECORDED_VALUE, IngestBatch, IngestConfig, LABEL_COLUMN_PREFIX, OtapConfig,
    OtapMetricBatch, OtapNormalizer, OtapPayloadType, RW2_CONTENT_TYPE, Rw2Config, Rw2Decoder,
    is_stale_nan,
};

#[derive(Debug, PartialEq, Eq)]
struct CanonicalRow {
    name: String,
    series_id: u64,
    timestamp_ms: i64,
    value_bits: u64,
    stale_nan: bool,
    labels: BTreeMap<String, String>,
}

fn extract_rows(out: &IngestBatch) -> Vec<CanonicalRow> {
    let batch = &out.batch;
    let names = batch.column(0).as_dictionary::<UInt32Type>();
    let name_vals = names
        .values()
        .as_any()
        .downcast_ref::<StringViewArray>()
        .unwrap();
    let series_ids = batch.column(1).as_primitive::<UInt64Type>();
    let timestamps = batch.column(2).as_primitive::<TimestampMillisecondType>();
    let values = batch.column(3).as_primitive::<Float64Type>();

    let mut label_cols = Vec::new();
    for (idx, field) in batch.schema().fields().iter().enumerate() {
        if let Some(key) = field.name().strip_prefix(LABEL_COLUMN_PREFIX) {
            let dict = batch.column(idx).as_dictionary::<UInt32Type>();
            let vals = dict
                .values()
                .as_any()
                .downcast_ref::<StringViewArray>()
                .unwrap();
            label_cols.push((key.to_owned(), dict, vals));
        }
    }

    (0..batch.num_rows())
        .map(|row| {
            let mut labels = BTreeMap::new();
            for (key, dict, vals) in &label_cols {
                if dict.is_valid(row) {
                    labels.insert(
                        key.clone(),
                        vals.value(dict.keys().value(row) as usize).to_owned(),
                    );
                }
            }
            let val = values.value(row);
            CanonicalRow {
                name: name_vals.value(names.keys().value(row) as usize).to_owned(),
                series_id: series_ids.value(row),
                timestamp_ms: timestamps.value(row),
                value_bits: val.to_bits(),
                stale_nan: is_stale_nan(val),
                labels,
            }
        })
        .collect()
}

/// Builds an OTAP batch matching the exact Go RW 2.0 fixture in `testdata/ingest/rw2/basic.snappy.bin`,
/// using the same schema shapes emitted by `prometheus/scrape.rs`.
fn build_otap_matching_go_rw2_fixture() -> OtapMetricBatch {
    let plain = HashMap::from([("encoding".to_owned(), "plain".to_owned())]);

    let res_fields = Fields::from(vec![
        Field::new("id", DataType::UInt16, false).with_metadata(plain.clone()),
    ]);
    let res_struct = StructArray::new(
        res_fields.clone(),
        vec![Arc::new(UInt16Array::from(vec![0u16, 0, 0])) as ArrayRef],
        None,
    );
    let metrics = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt16, false).with_metadata(plain.clone()),
            Field::new("resource", DataType::Struct(res_fields), false),
            Field::new("metric_type", DataType::UInt8, false),
            Field::new("name", DataType::Utf8, false),
        ])),
        vec![
            Arc::new(UInt16Array::from(vec![0u16, 1, 2])),
            Arc::new(res_struct),
            Arc::new(UInt8Array::from(vec![2u8, 1, 4])),
            Arc::new(StringArray::from(vec![
                "http_requests_total",
                "http.server.duration.seconds",
                "rpc_duration_seconds",
            ])),
        ],
    )
    .unwrap();

    // 6 scalar data points matching rows 0..6 of the Go RW 2.0 fixture.
    let dp = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::UInt32, false).with_metadata(plain.clone()),
            Field::new("parent_id", DataType::UInt16, false).with_metadata(plain.clone()),
            Field::new(
                "time_unix_nano",
                DataType::Timestamp(TimeUnit::Nanosecond, Some("UTC".into())),
                false,
            ),
            Field::new("double_value", DataType::Float64, true),
            Field::new("flags", DataType::UInt32, false),
        ])),
        vec![
            Arc::new(UInt32Array::from(vec![0u32, 1, 2, 3, 4, 5])),
            Arc::new(UInt16Array::from(vec![0u16, 0, 0, 0, 1, 1])),
            Arc::new(
                TimestampNanosecondArray::from(vec![
                    1_700_000_000_000_000_000i64,
                    1_700_000_015_000_000_000,
                    1_700_000_030_000_000_000,
                    1_700_000_000_000_000_000,
                    1_700_000_005_000_000_000,
                    1_700_000_020_000_000_000,
                ])
                .with_timezone("UTC"),
            ),
            Arc::new(Float64Array::from(vec![
                Some(42.5),
                Some(50.0),
                None,
                Some(42.5),
                Some(-0.125),
                Some(std::f64::consts::PI),
            ])),
            Arc::new(UInt32Array::from(vec![
                0u32,
                0,
                DATA_POINT_FLAG_NO_RECORDED_VALUE,
                0,
                0,
                0,
            ])),
        ],
    )
    .unwrap();

    // Attributes using Dict(UInt8, Utf8) keys and Dict(UInt16, Utf8) values (scrape.rs schema).
    let key_names = vec!["job", "method", "replica", "status", "env", "service.name"];
    let val_names = vec!["api", "GET", "ha-a", "ha-b", "200", "prod", "checkout-π"];
    let mut pids = Vec::new();
    let mut k_idx = Vec::new();
    let mut v_idx = Vec::new();

    for (dp_id, rep) in [(0u32, 2u16), (1, 2), (2, 3), (3, 3)] {
        for (k, v) in [(0u8, 0u16), (1, 1), (2, rep), (3, 4)] {
            pids.push(dp_id);
            k_idx.push(k);
            v_idx.push(v);
        }
    }
    for dp_id in [4u32, 5] {
        for (k, v) in [(4u8, 5u16), (5, 6)] {
            pids.push(dp_id);
            k_idx.push(k);
            v_idx.push(v);
        }
    }

    let key_dict = DictionaryArray::<UInt8Type>::try_new(
        UInt8Array::from(k_idx),
        Arc::new(StringArray::from(key_names)),
    )
    .unwrap();
    let val_dict = DictionaryArray::<UInt16Type>::try_new(
        UInt16Array::from(v_idx),
        Arc::new(StringArray::from(val_names)),
    )
    .unwrap();
    let dp_attrs = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("parent_id", DataType::UInt32, false).with_metadata(plain.clone()),
            Field::new("key", key_dict.data_type().clone(), false),
            Field::new("type", DataType::UInt8, false),
            Field::new("str", val_dict.data_type().clone(), true),
        ])),
        vec![
            Arc::new(UInt32Array::from(pids.clone())),
            Arc::new(key_dict),
            Arc::new(UInt8Array::from(vec![1u8; pids.len()])),
            Arc::new(val_dict),
        ],
    )
    .unwrap();

    // One skipped exponential histogram data point (matching the 1 histogram in Go RW 2.0 fixture).
    let exp_hist = RecordBatch::try_new(
        Arc::new(Schema::new(vec![
            Field::new("parent_id", DataType::UInt16, false).with_metadata(plain),
        ])),
        vec![Arc::new(UInt16Array::from(vec![2u16]))],
    )
    .unwrap();

    OtapMetricBatch::default()
        .with_table(OtapPayloadType::UnivariateMetrics, metrics)
        .with_table(OtapPayloadType::NumberDataPoints, dp)
        .with_table(OtapPayloadType::NumberDpAttrs, dp_attrs)
        .with_table(OtapPayloadType::ExpHistogramDataPoints, exp_hist)
}

#[test]
fn otap_matches_go_rw2_fixture_row_for_row() {
    let fixture_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../testdata/ingest/rw2/basic.snappy.bin");
    let snappy_bytes = std::fs::read(fixture_path).unwrap();

    let ingest_cfg = IngestConfig::default().with_replica_labels(["replica"]);

    let mut rw2 = Rw2Decoder::new(Rw2Config::default().with_ingest(ingest_cfg.clone()));
    let rw2_out = rw2
        .decode_http(RW2_CONTENT_TYPE, ["snappy"], &snappy_bytes)
        .unwrap();

    let mut otap = OtapNormalizer::new(OtapConfig::default().with_ingest(ingest_cfg));
    let otap_out = otap
        .normalize(&build_otap_matching_go_rw2_fixture())
        .unwrap();

    assert_eq!(
        otap_out.stats.written_samples,
        rw2_out.stats.written_samples
    );
    assert_eq!(
        otap_out.stats.skipped_histograms,
        rw2_out.stats.skipped_histograms
    );

    let rw2_rows = extract_rows(&rw2_out);
    let otap_rows = extract_rows(&otap_out);
    assert_eq!(otap_rows, rw2_rows);
    assert!(otap_rows[2].stale_nan);
    assert_eq!(otap_rows[0].series_id, otap_rows[2].series_id);
}
