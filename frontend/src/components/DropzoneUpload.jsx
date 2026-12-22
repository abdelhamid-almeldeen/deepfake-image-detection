import { useState } from "react";
import { formatBytes } from "../utils/format.js";

export default function DropzoneUpload({
  fileInputRef,
  selectedFile,
  previewUrl,
  onSelectFile,
  onClearFile,
}) {
  const [isDragging, setIsDragging] = useState(false);

  const handleFileInputChange = (event) => {
    const file = event.target.files?.[0];
    if (file) {
      onSelectFile(file);
    }
  };

  const handleDrop = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      onSelectFile(file);
    }
  };

  const handleDragOver = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(true);
  };

  const handleDragLeave = (event) => {
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
  };

  return (
    <div className="input-block">
      <div className="section-heading">
        <h2 className="control-step-heading">01 · Upload or Pick Test Image</h2>
        {selectedFile && (
          <button type="button" className="link-button" onClick={onClearFile}>
            Clear Upload
          </button>
        )}
      </div>

      <div
        className={`dropzone ${isDragging ? "dropzone-active" : ""} ${
          selectedFile ? "dropzone-filled" : ""
        }`}
        onDrop={handleDrop}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onClick={() => fileInputRef.current?.click()}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
        role="button"
        tabIndex={0}
        aria-label="Upload image by clicking or dragging and dropping"
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          className="sr-only"
          onChange={handleFileInputChange}
        />
        {previewUrl && selectedFile ? (
          <div className="dropzone-preview">
            <img src={previewUrl} alt="Uploaded preview" className="preview-thumb" />
            <div className="file-meta">
              <span className="file-name">{selectedFile.name}</span>
              <span className="file-size">{formatBytes(selectedFile.size)}</span>
              <span className="file-hint">Click or drop another image to replace</span>
            </div>
          </div>
        ) : (
          <div className="dropzone-empty">
            <div className="dropzone-icon" aria-hidden="true">
              +
            </div>
            <p className="dropzone-title">Drag &amp; drop an image or click to browse</p>
            <p className="dropzone-subtitle">
              Standardized server-side to 256×256 RGB before inference &amp; XAI
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
