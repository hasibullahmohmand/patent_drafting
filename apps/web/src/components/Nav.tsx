"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  ["/", "Studio"],
  ["/documents", "Documents"],
  ["/retrieval", "Retrieval Explorer"],
  ["/experiments", "Experiments"],
];

export function Nav() {
  const path = usePathname();
  return (
    <nav className="topbar">
      <span className="brand">ARIES Patent Studio</span>
      {LINKS.map(([href, label]) => (
        <Link key={href} href={href} className={(href === "/" ? path === "/" : path.startsWith(href)) ? "active" : ""}>
          {label}
        </Link>
      ))}
      <span style={{ marginLeft: "auto", fontSize: 12, color: "#98a2b3" }}>local · synthetic data · free models only</span>
    </nav>
  );
}
