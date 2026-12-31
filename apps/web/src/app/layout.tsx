import type { ReactNode } from "react";
import "./globals.css";

export const metadata = {
  title: "ARIES, patent taslaklama",
  description: "Uzman onaylı patent analizi, istem ve tarifname taslaklama.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="tr">
      <body>{children}</body>
    </html>
  );
}
