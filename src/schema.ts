import type { Field } from "./grammar.ts";

export const CATEGORIES = ["meals", "travel", "lodging", "software", "supplies"];
export const CURRENCIES = ["USD", "EUR", "GBP"];
export const expense = (categories = CATEGORIES, currencies = CURRENCIES): Field[] => [
  { name: "vendor", type: "string", max: 32 },
  { name: "category", type: "enum", values: categories },
  { name: "amount", type: "amount" },
  { name: "currency", type: "enum", values: currencies },
  { name: "billable", type: "boolean" },
];
