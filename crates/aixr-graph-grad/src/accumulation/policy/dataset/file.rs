//! Native bounded JSON-lines reader. Only row offsets, lengths and digests
//! are retained during the initial scan. Each random-access sample reads
//! and parses its exact indexed bytes, not an in-memory dataset clone.
use super::*;
use std::{
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JsonLinesLimits {
    pub max_records: usize,
    pub max_record_bytes: usize,
    pub max_file_bytes: u64,
}
impl Default for JsonLinesLimits {
    fn default() -> Self {
        Self {
            max_records: 1_048_576,
            max_record_bytes: 16 * 1024 * 1024,
            max_file_bytes: 16 * 1024 * 1024 * 1024,
        }
    }
}
#[derive(Debug, Clone, Copy)]
struct Record {
    offset: u64,
    len: usize,
    digest: u64,
}
#[derive(Debug)]
pub struct JsonLinesSource {
    reader: BufReader<File>,
    records: Vec<Record>,
    fingerprint: u64,
    file_bytes: u64,
}
fn io(e: std::io::Error) -> Error {
    invalid(format!("dataset file I/O: {e}"))
}
impl JsonLinesSource {
    /// The size and number of rows are caller-bounded before indexing.
    /// Rows are parsed only on demand; changed rows fail digest checks.
    /// Fingerprints detect accidental changes, not malicious replacement.
    pub fn open(path: impl AsRef<Path>, limits: JsonLinesLimits) -> Result<Self> {
        if limits.max_records == 0 || limits.max_record_bytes == 0 {
            return Err(invalid("positive JSON-lines limits required"));
        }
        let file = File::open(path).map_err(io)?;
        let meta = file.metadata().map_err(io)?;
        if !meta.is_file() {
            return Err(invalid("dataset source must be a regular file"));
        }
        let file_bytes = meta.len();
        if file_bytes > limits.max_file_bytes {
            return Err(Error::Limit("dataset file bytes"));
        }
        let mut reader = BufReader::new(file);
        let mut records = Vec::new();
        let mut offset = 0u64;
        let mut identity = BASIS;
        let line_limit = u64::try_from(limits.max_record_bytes)
            .map_err(|_| Error::Overflow)?
            .checked_add(1)
            .ok_or(Error::Overflow)?;
        let mut line = Vec::new();
        loop {
            line.clear();
            let n = (&mut reader)
                .take(line_limit)
                .read_until(b'\n', &mut line)
                .map_err(io)?;
            if n == 0 {
                break;
            }
            if n > limits.max_record_bytes {
                return Err(Error::Limit("dataset record bytes"));
            }
            if records.len() >= limits.max_records {
                return Err(Error::Limit("dataset file records"));
            }
            if line.iter().all(u8::is_ascii_whitespace) {
                return Err(invalid("empty dataset record"));
            }
            let digest = hash_more(BASIS, &line);
            records.try_reserve(1).map_err(|_| Error::Allocation)?;
            records.push(Record {
                offset,
                len: n,
                digest,
            });
            offset = offset.checked_add(n as u64).ok_or(Error::Overflow)?;
            if offset > file_bytes {
                return Err(invalid("dataset file changed while indexing"));
            }
            identity = hash_more(identity, &line);
        }
        if records.is_empty() {
            return Err(invalid("empty dataset file"));
        }
        if offset != file_bytes || reader.get_ref().metadata().map_err(io)?.len() != file_bytes {
            return Err(invalid("dataset file changed while indexing"));
        }
        identity = hash_more(identity, &(records.len() as u64).to_le_bytes());
        Ok(Self {
            reader,
            records,
            fingerprint: identity,
            file_bytes,
        })
    }
}
impl BatchSource for JsonLinesSource {
    fn sample_count(&self) -> usize {
        self.records.len()
    }
    fn fingerprint(&self) -> u64 {
        self.fingerprint
    }
    fn read(&mut self, index: usize) -> Result<BatchSample> {
        let record = *self
            .records
            .get(index)
            .ok_or_else(|| invalid("dataset record index"))?;
        if self.reader.get_ref().metadata().map_err(io)?.len() != self.file_bytes {
            return Err(invalid("dataset file size changed"));
        }
        let mut row = reserve(record.len)?;
        row.resize(record.len, 0u8);
        self.reader
            .seek(SeekFrom::Start(record.offset))
            .map_err(io)?;
        self.reader.read_exact(&mut row).map_err(io)?;
        if hash_more(BASIS, &row) != record.digest {
            return Err(invalid("indexed dataset record changed"));
        }
        Ok(serde_json::from_slice(&row)?)
    }
}
