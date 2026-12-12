import { useCallback, useEffect, useState } from 'react';
import { ChatView } from './components/ChatView';
import { CVScreeningView } from './components/CVScreeningView';
import { Sidebar, type SidebarDrawerTab } from './components/Sidebar';
import { useChatStream } from './hooks/useChatStream';
import { useCVScreening } from './hooks/useCVScreening';
import { useVectorStore } from './hooks/useVectorStore';
import { checkApiHealth } from './services/api';
import type { AppMode, RAGConfig } from './types/api';

export default function App() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [appMode, setAppMode] = useState<AppMode>('chat');
  const [activeDrawer, setActiveDrawer] = useState<SidebarDrawerTab>(null);
  const [isOnline, setIsOnline] = useState(false);
  const [statusMsg, setStatusMsg] = useState('Đang kiểm tra kết nối...');

  const [ragConfig, setRagConfig] = useState<RAGConfig>({
    strategy: 'hybrid',
    topK: 6,
    threshold: 0.35,
  });

  const refreshHealth = useCallback(async () => {
    const res = await checkApiHealth();
    setIsOnline(res.online);
    setStatusMsg(res.message);
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  const chat = useChatStream();
  const vectorStore = useVectorStore(isOnline);
  const cv = useCVScreening(isOnline);

  return (
    <div className="flex min-h-screen bg-white text-[#1F1F1F]">
      <Sidebar
        isOpen={sidebarOpen}
        onToggle={() => setSidebarOpen((o) => !o)}
        appMode={appMode}
        onChangeMode={setAppMode}
        isOnline={isOnline}
        statusMsg={statusMsg}
        onRefreshHealth={() => void refreshHealth()}
        activeDrawer={activeDrawer}
        onChangeDrawer={setActiveDrawer}
        sessionId={chat.sessionId}
        onNewChat={chat.createNewChat}
        onChangeSessionId={chat.changeSessionId}
        onClearSession={chat.clearCurrentSession}
        ragConfig={ragConfig}
        onChangeRagConfig={setRagConfig}
        vectorStats={vectorStore.stats}
        vectorChunks={vectorStore.chunksData}
        vectorBusy={vectorStore.busy}
        onUploadDoc={vectorStore.handleUpload}
        onDeleteByFile={vectorStore.handleDeleteByFile}
        onDeleteByIds={vectorStore.handleDeleteByIds}
        onResetVector={vectorStore.handleReset}
        sampleCriteria={cv.sampleCriteria}
        criteria={cv.criteria}
        onChangeCriteria={cv.setCriteria}
      />

      <main className="flex-1 min-w-0">
        {appMode === 'chat' ? (
          <ChatView
            messages={chat.messages}
            isStreaming={chat.isStreaming}
            ragConfig={ragConfig}
            vectorStats={vectorStore.stats}
            attachedDataset={chat.attachedDataset}
            uploadingDataset={chat.uploadingDataset}
            datasetError={chat.datasetError}
            onAttachDataset={chat.attachDataset}
            onRemoveDataset={chat.removeDataset}
            onSendMessage={chat.sendMessage}
            onStopStreaming={chat.stopStreaming}
            onOpenKnowledgeDrawer={() => setActiveDrawer('knowledge')}
            onOpenSettingsDrawer={() => setActiveDrawer('settings')}
          />
        ) : (
          <CVScreeningView
            criteria={cv.criteria}
            batchResults={cv.batchResults}
            loading={cv.loading}
            onScreenBatch={cv.runBatchScreening}
            onScreenText={cv.runTextScreening}
          />
        )}
      </main>
    </div>
  );
}
