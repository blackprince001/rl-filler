import Segmented from "./Segmented";

const SCOPES = [
  { value: "mine", label: "Mine" },
  { value: "all", label: "Everyone" },
];

export default function ScopeToggle({ scope, onChange }) {
  return <Segmented label="Whose games" options={SCOPES} value={scope} onChange={onChange} />;
}
