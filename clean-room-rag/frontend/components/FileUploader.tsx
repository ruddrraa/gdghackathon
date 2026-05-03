import { useRef } from "react";

interface Props {
  onUpload: (file: File) => void;
  isLoading: boolean;
  chunksIndexed: number | null;
}

const ACCEPTED = ".pdf,.docx,.txt,.md,.markdown,.tex";
const MAX_BYTES = 20 * 1024 * 1024;

export default function FileUploader({ onUpload, isLoading, chunksIndexed }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (file.size > MAX_BYTES) {
      alert("File exceeds 20MB limit.");
      return;
    }

    const ext = file.name.split(".").pop()?.toLowerCase();
    if (!["pdf", "docx", "txt", "md", "markdown", "tex"].includes(ext ?? "")) {
      alert("Only PDF, DOCX, TXT, MD/MARKDOWN, and TEX files are supported.");
      return;
    }

    onUpload(file);
    if (inputRef.current) inputRef.current.value = "";
  };

  return (
    <div className="file-uploader">
      <input
        ref={inputRef}
        id="file-input"
        className="file-input"
        type="file"
        accept={ACCEPTED}
        onChange={handleChange}
        disabled={isLoading}
      />
      <label
        htmlFor="file-input"
        className={`upload-btn ${isLoading ? "disabled" : ""}`}
        aria-disabled={isLoading}
      >
        {isLoading ? "Indexing..." : "Upload PDF, DOCX, TXT, MD, or TEX"}
      </label>
      {chunksIndexed != null && (
        <span className="chunk-badge">{chunksIndexed} chunks indexed</span>
      )}
    </div>
  );
}
