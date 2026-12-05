"use client";

import CompanyForensicsView from "@/components/company/CompanyForensicsView";
import CompanyTechnicalView from "@/components/company/CompanyTechnicalView";
import FundamentalsPanel from "@/components/fundamentals/FundamentalsPanel";
import { useTicker } from "@/lib/ticker-context";

export default function Company() {
  const { ticker } = useTicker();
  // key restarts each view (and its loading state) whenever the selected ticker changes
  return (
    <div className="space-y-6">
      <CompanyTechnicalView key={`tech-${ticker}`} ticker={ticker} />
      <FundamentalsPanel key={`fund-${ticker}`} ticker={ticker} />
    </div>
  );
  // key restarts the view (and its loading state) whenever the selected ticker changes
  return (
    <div className="space-y-5">
      <CompanyTechnicalView key={`technical-${ticker}`} ticker={ticker} />
      <CompanyForensicsView key={`forensics-${ticker}`} ticker={ticker} />
    </div>
  );
}
