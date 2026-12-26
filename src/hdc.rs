#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HiperVector(pub [u64; 16]);

impl HiperVector {
    /// FNV-1a sobre UTF-8, expandido con SplitMix64.
    pub fn de_texto(texto: &str) -> Self {
        let mut estado = 0xcbf29ce484222325_u64;
        for b in texto.bytes() {
            estado = (estado ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
        Self::expandir(estado)
    }

    /// Superpone bigramas y trigramas para conservar semejanzas ortográficas.
    /// Los alias explícitos aportan vocabulario anatómico en ambos idiomas.
    pub fn de_etiqueta(texto: &str) -> Self {
        let normalizada: String = texto
            .to_lowercase()
            .chars()
            .map(|c| match c {
                'á' => 'a',
                'é' => 'e',
                'í' => 'i',
                'ó' => 'o',
                'ú' | 'ü' => 'u',
                _ => c,
            })
            .collect();
        let mut rasgos = Vec::new();
        for token in normalizada
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
        {
            let palabra = match token {
                "estatura" | "height" | "altura" => "altura",
                "hombro" | "shoulder" | "shoulders" => "hombros",
                "waist" => "cintura",
                "cadera" | "hips" => "caderas",
                "brazo" | "arms" => "brazos",
                "pierna" | "legs" => "piernas",
                "torax" | "chest" => "pecho",
                "cabeza" | "head" => "cabeza",
                otro => otro,
            };
            let caracteres: Vec<_> = format!("^{palabra}$").chars().collect();
            for n in [2, 3] {
                for tramo in caracteres.windows(n) {
                    rasgos.push(Self::de_texto(&tramo.iter().collect::<String>()));
                }
            }
        }
        if rasgos.is_empty() {
            Self::de_texto(&normalizada)
        } else {
            Self::bundle(&rasgos)
        }
    }

    fn expandir(mut estado: u64) -> Self {
        Self(std::array::from_fn(|_| {
            estado = estado.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = estado;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }))
    }

    pub fn bind(&self, otro: &Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] ^ otro.0[i]))
    }

    pub fn distancia(&self, otro: &Self) -> u32 {
        self.bind(otro).0.iter().map(|p| p.count_ones()).sum()
    }

    /// La suma con desbordamiento da un desempate independiente del orden.
    pub fn bundle(vectores: &[Self]) -> Self {
        if vectores.is_empty() {
            return Self::default();
        }
        if let [unico] = vectores {
            return *unico;
        }
        let semilla = vectores.iter().flat_map(|v| v.0).fold(0, u64::wrapping_add);
        let empate = Self::expandir(semilla);
        Self(std::array::from_fn(|i| {
            let mut palabra = 0;
            for bit in 0..64 {
                let mascara = 1 << bit;
                let unos = vectores.iter().filter(|v| v.0[i] & mascara != 0).count();
                let ceros = vectores.len() - unos;
                if unos > ceros || (unos == ceros && empate.0[i] & mascara != 0) {
                    palabra |= mascara;
                }
            }
            palabra
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::HiperVector as H;

    #[test]
    fn conserva_rasgos_sin_acercar_etiquetas_ajenas() {
        let hombros = H::de_etiqueta("Hombros");
        assert_eq!(hombros, H::de_etiqueta("shoulder"));
        assert_eq!(H::de_etiqueta("estatura"), H::de_etiqueta("altura"));
        assert!(hombros.distancia(&H::de_etiqueta("hombroz")) < 328);
        assert!(hombros.distancia(&H::de_etiqueta("cintura")) > 328);
    }

    #[test]
    fn operaciones() {
        let a = H::de_texto("tórax");
        let b = H::de_texto("pierna");
        assert_eq!(a, H::de_texto("tórax"));
        assert_ne!(a, b);
        assert_eq!(a.bind(&b).bind(&b), a);
        assert_eq!(a.distancia(&a), 0);
        assert_eq!(a.distancia(&a.bind(&H([u64::MAX; 16]))), 1024);
        assert_eq!(H::bundle(&[a, b, b]), b);
        assert_eq!(H::bundle(&[a, b]), H::bundle(&[b, a]));
        assert_eq!(H::bundle(&[]), H::default());
    }
}
