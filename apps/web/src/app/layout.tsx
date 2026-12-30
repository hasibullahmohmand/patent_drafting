import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = { title: "Patent Asistanı", description: "Uzman denetimli patent taslağı hazırlama" };

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="tr">
      <body>{children}</body>
    </html>
  );
}
