"use client";

import { useEffect, useState } from "react";
import { api, message } from "@/lib/api";
import type { MemoryItem } from "@/lib/types";

export function MemoryView() {
  const [items, setItems] = useState<MemoryItem[]>();
  const [error, setError] = useState("");
  useEffect(() => { api.memory().then(setItems, (problem) => setError(message(problem))); }, []);

  return (
    <main className="work">
      <h1>Kurumsal hafıza</h1>
      <p className="lead-left">Uzmanın onaylayıp paylaştığı tanımlar. Yeni projelerde Excel kayıtlarıyla birlikte aranır.</p>
      {error && <p className="problem" role="alert">{error}</p>}
      {items?.length === 0 && <p className="card">Henüz kayıt yok. Bir projeyi tamamlayınca “Kurumsal hafızaya ekle” düğmesiyle ekleyebilirsiniz.</p>}
      {items && items.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead><tr><th>Unsur</th><th>Onaylanan tanım</th><th>Proje</th><th>Sürüm</th><th>Tarih</th></tr></thead>
            <tbody>
              {items.map((item) => (
                <tr key={item.id}>
                  <td><strong>{item.element_name}</strong></td><td>{item.text}</td><td>{item.project}</td><td>{item.version}</td>
                  <td>{new Date(item.approved_at).toLocaleDateString("tr-TR")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </main>
  );
}
