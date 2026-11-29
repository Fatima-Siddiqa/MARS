"use client";

import CompanyForensicsView from "@/components/company/CompanyForensicsView";
import CompanyTechnicalView from "@/components/company/CompanyTechnicalView";
import { useTicker } from "@/lib/ticker-context";

export default function Company() {
  const { ticker } = useTicker();
  // key restarts the view (and its loading state) whenever the selected ticker changes
  return (
    <div className="space-y-5">
      <CompanyTechnicalView key={`technical-${ticker}`} ticker={ticker} />
      <CompanyForensicsView key={`forensics-${ticker}`} ticker={ticker} />
    </div>
  );
}
