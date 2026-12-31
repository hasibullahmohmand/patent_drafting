# PAKET 7 — Koruma Stratejisi ve İstem Mühendisliği

## 1. Gereksinimler ve Mimari Kararlar
- `ProtectionStrategyAlternative` ve `generate_strategy_alternatives()` (`packages/drafting/claims.py`) eklendi.
- Uzmana 3 farklı koruma alternatifi sunulur: Geniş Sistem Koruması, Dengeli / Ayırt Edici Koruma (onaylı önceki teknik farklarını kullanır) ve Çift Kategori (Bağımsız Sistem + Bağımsız Yöntem).
- Onaylanmamış strateji olmadan nihai istem üretimi engellenir; çoklu bağımsız istemler ve DAG bağımlılık yolları desteklenir.
- Her istem modülü unsur, proposition, hedef, terminoloji sürümü ve kaynak kanıtına bağlıdır.

## 2. Değişen Dosyalar
- `packages/drafting/claims.py`
- API & Frontend bağlantısı: `GET /projects/{project_key}/strategy/alternatives` ve Tab 4 alternatif seçici.
