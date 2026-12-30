import type { Section } from "@/lib/types";

export function SpecificationText({ sections }: { sections: Section[] }) {
  return (
    <>
      {sections.map((section) => (
        <section key={section.title} className="spec-section">
          <h3>{section.title}</h3>
          {section.paragraphs.map((text, index) => <p key={index} className={text.startsWith("[UZMAN") ? "todo" : undefined}>{text}</p>)}
          {section.warnings.map((warning) => <p key={warning} className="warning">⚠ {warning}</p>)}
        </section>
      ))}
    </>
  );
}
