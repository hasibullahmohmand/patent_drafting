import { Suspense } from "react";
import { Workspace } from "@/components/Workspace";

export default function Page() {
  return (
    <Suspense fallback={<div style={{ padding: 20 }}>Loading…</div>}>
      <Workspace />
    </Suspense>
  );
}
