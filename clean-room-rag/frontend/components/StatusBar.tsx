interface Props {
  status: "idle" | "loading" | "ingesting" | "error" | "ready";
  message: string;
}

export default function StatusBar({ status, message }: Props) {
  if (status === "idle" || !message) return null;

  return (
    <div className={`status-bar ${status}`} role="status" aria-live="polite">
      {message}
    </div>
  );
}
