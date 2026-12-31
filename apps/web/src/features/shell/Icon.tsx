const PATHS = {
  home: "M4 11l8-7 8 7M6 9.5V20h12V9.5M10 20v-6h4v6",
  map: "M4 5h5v5H4zM15 5h5v5h-5zM9.5 14.5h5v5h-5zM9 7.5h6M6.5 10v3l4 1.5M17.5 10v3l-4 1.5",
  log: "M12 7v5l3.5 2M12 3.5a8.5 8.5 0 1 1-8 5.6M4 4v5h5",
  tests: "M9 3.5h6M10 3.5V9l-5 9a1.7 1.7 0 0 0 1.5 2.5h11A1.7 1.7 0 0 0 19 18l-5-9V3.5M7.5 15h9",
  plus: "M12 5v14M5 12h14",
  you: "M12 11.5a3.8 3.8 0 1 0 0-7.6 3.8 3.8 0 0 0 0 7.6M4.5 20.5c.6-4 3.4-6 7.5-6s6.9 2 7.5 6",
  model:
    "M12 3.5l1.9 5.1 5.1 1.9-5.1 1.9L12 17.5l-1.9-5.1L5 10.5l5.1-1.9zM18.5 15.5l.9 2.1 2.1.9-2.1.9-.9 2.1-.9-2.1-2.1-.9 2.1-.9z",
  search: "M10.5 17a6.5 6.5 0 1 0 0-13 6.5 6.5 0 0 0 0 13M15.5 15.5L20 20",
  rule: "M4 7h9M4 12h6M4 17h9M15 15.5l2 2 4-4.5",
  check: "M5 12.5l4.5 4.5L19 7.5",
  cross: "M6 6l12 12M18 6L6 18",
  right: "M9 5l7 7-7 7",
  left: "M15 5l-7 7 7 7",
  down: "M5 9l7 7 7-7",
  panel: "M4 5h16v14H4zM14.5 5v14",
  menu: "M4 7h16M4 12h16M4 17h16",
  file: "M6 3.5h8l4 4v13H6zM14 3.5v4h4M9 12h6M9 16h6",
  image: "M4 5h16v14H4zM4 16l4.5-4.5 4 4 2.5-2.5 5 5M15.5 9.5h.01",
  talk: "M4 5h12v8H9l-3.5 3v-3H4zM19 9h1.5v8H19v3l-3.5-3H11",
  play: "M8 5l11 7-11 7z",
  redo: "M19.5 12a7.5 7.5 0 1 1-2.2-5.3L20 9.4M20 4.5v4.9h-4.9",
} as const;

export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  return (
    <svg className="icon" viewBox="0 0 24 24" width={size} height={size} aria-hidden>
      <path d={PATHS[name]} />
    </svg>
  );
}

/** Share of a whole as a ring; the number inside says the same in figures. */
export function Ring({
  value,
  total,
  size = 132,
  bad = false,
}: {
  value: number;
  total: number;
  size?: number;
  bad?: boolean;
}) {
  const r = 44;
  const length = 2 * Math.PI * r;
  return (
    <div className={bad ? "ring ring-bad" : "ring"} style={{ width: size, height: size }}>
      <svg viewBox="0 0 100 100" aria-hidden>
        <circle cx="50" cy="50" r={r} />
        {value > 0 && (
          <circle
            className="ring-value"
            cx="50"
            cy="50"
            r={r}
            strokeDasharray={`${(value / total) * length} ${length}`}
          />
        )}
      </svg>
      <p>
        <strong>{value}</strong>
        <span>/ {total}</span>
      </p>
    </div>
  );
}
