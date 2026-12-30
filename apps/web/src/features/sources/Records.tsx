import type { CorporateRecord } from "@/lib/types";

export function Records({ records }: { records: CorporateRecord[] }) {
  if (records.length === 0) return <p className="small muted">Kurumsal tabloda benzer kayıt bulunamadı. Öneriler yalnızca buluş metnine dayanıyor.</p>;
  return (
    <details className="records">
      <summary>Kaynakları göster: {records.length} benzer kurumsal kayıt</summary>
      <p className="small muted">Bu kayıtlar yalnızca cümle kuruluşu için örnektir. İçindeki özellikler bu buluşa taşınmaz.</p>
      <ul>
        {records.map((record) => (
          <li key={record.source_id}>
            <p>{record.definition}</p>
            <p className="small muted">
              <strong>{record.source_id}</strong> · {record.title}{" "}
              {record.approved_memory && <span className="badge good">Onaylı hafıza</span>}{" "}
              {record.same_name && <span className="badge">Aynı ad</span>}{" "}
              <span title="İki metnin anlamca yakınlığı. Bir olasılık veya doğruluk oranı değildir.">
                benzerlik {record.similarity.toLocaleString("tr-TR", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
              </span>
            </p>
          </li>
        ))}
      </ul>
    </details>
  );
}
