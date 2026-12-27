import { useEffect, useState } from "react";

/** Loads data for a key. Returns undefined while loading and null if it failed. */
export function useFetched(key, load) {
  const [result, setResult] = useState({ key: null });

  useEffect(() => {
    let stale = false;
    const settle = (data) => !stale && setResult({ key, data });
    load().then(settle, () => settle(null));
    return () => {
      stale = true;
    };
    // `key` stands for everything `load` closes over.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  return result.key === key ? result.data : undefined;
}
