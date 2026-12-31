use crate::{add, mul, Error, Model, Real, Result};
struct Cache<T: Real> {
    keys: Vec<T>,
    values: Vec<T>,
}

/// Causal incremental sequence bound to immutable model weights. Cache holds
/// rotated keys and unrotated values, one row per token per layer.
pub struct Session<'a, T: Real> {
    model: &'a Model<T>,
    cache: Vec<Cache<T>>,
    position: usize,
}
impl<'a, T: Real> Session<'a, T> {
    pub(crate) fn new(model: &'a Model<T>) -> Result<Self> {
        let mut cache = Vec::new();
        cache
            .try_reserve_exact(model.config.layers)
            .map_err(|_| Error::Allocation)?;
        for _ in 0..model.config.layers {
            cache.push(Cache {
                keys: Vec::new(),
                values: Vec::new(),
            });
        }
        Ok(Self {
            model,
            cache,
            position: 0,
        })
    }
    pub fn position(&self) -> usize {
        self.position
    }
    /// Logical live cache bytes, not allocator capacity or process RSS.
    pub fn cache_bytes(&self) -> Result<usize> {
        mul(
            mul(
                mul(mul(self.position, self.model.config.kv_width()?)?, 2)?,
                self.cache.len(),
            )?,
            std::mem::size_of::<T>(),
        )
    }
    pub fn reset(&mut self) {
        self.truncate(0);
    }
    /// Keep an existing prefix; cannot advance position.
    pub fn rewind(&mut self, prefix: usize) -> Result<()> {
        if prefix > self.position {
            return Err(Error::Invalid("rewind past cache"));
        }
        self.truncate(prefix);
        Ok(())
    }
    fn truncate(&mut self, prefix: usize) {
        let size = prefix * self.model.config.kv_width().expect("validated config");
        for c in &mut self.cache {
            c.keys.truncate(size);
            c.values.truncate(size);
        }
        self.position = prefix;
    }
    pub fn decode(&mut self, token: usize) -> Result<Vec<T>> {
        let mut rows = self.append(&[token])?;
        Ok(rows.pop().expect("one row"))
    }
    /// Appends tokens atomically: errors restore logical cache lengths and
    /// position (reserved allocation capacity may remain).
    pub fn append(&mut self, tokens: &[usize]) -> Result<Vec<Vec<T>>> {
        let c = &self.model.config;
        let end = add(self.position, tokens.len())?;
        if end > c.max_sequence || mul(tokens.len(), c.vocab)? > c.max_elements {
            return Err(Error::Limit);
        }
        for &t in tokens {
            if t >= c.vocab {
                return Err(Error::Token(t));
            }
        }
        let reserve = mul(tokens.len(), c.kv_width()?)?;
        for layer in &mut self.cache {
            layer
                .keys
                .try_reserve_exact(reserve)
                .map_err(|_| Error::Allocation)?;
            layer
                .values
                .try_reserve_exact(reserve)
                .map_err(|_| Error::Allocation)?;
        }
        let start = self.position;
        let mut rows = Vec::new();
        rows.try_reserve_exact(tokens.len())
            .map_err(|_| Error::Allocation)?;
        for &token in tokens {
            match self.step(token) {
                Ok(row) => rows.push(row),
                Err(e) => {
                    self.truncate(start);
                    return Err(e);
                }
            }
        }
        Ok(rows)
    }
    fn step(&mut self, token: usize) -> Result<Vec<T>> {
        let mut x = self.model.embed(token)?;
        for (l, cache) in self.model.weights.layers.iter().zip(&mut self.cache) {
            let (q, k, v) = self.model.qkv(&x, l, self.position)?;
            cache.keys.extend(k);
            cache.values.extend(v);
            let att = self.model.attend(&q, &cache.keys, &cache.values)?;
            x = self.model.finish_layer(&x, l, &att)?;
        }
        let logits = self.model.logits(&x)?;
        self.position += 1;
        Ok(logits)
    }
}
