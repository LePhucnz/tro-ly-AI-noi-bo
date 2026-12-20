import { useCallback, useEffect, useState } from 'react';
import { CandidateJoinPage } from './components/CandidateJoinPage';
import { ChatView } from './components/ChatView';
import { CVScreeningView } from './components/CVScreeningView';
import { InterviewView } from './components/InterviewView';
import { Sidebar, type SidebarDrawerTab } from './components/Sidebar';
import { useChatStream } from './hooks/useChatStream';
import { useCVScreening } from './hooks/useCVScreening';
import { useVectorStore } from './hooks/useVectorStore';
import { checkApiHealth } from './services/api';
import type { AppMode, CVScreeningResult, InterviewInviteDraft, RAGConfig } from './types/api';

function extractJoinRoomId(pathname: string): string | null {
  const match = pathname.match(/^\/join\/([^/?#]+)/);
  return match ? decodeURIComponent(match[1]) : null;
}

export default function App() {
  const candidateRoomId = extractJoinRoomId(window.location.pathname);
  if (candidateRoomId) {
    return <CandidateJoinPage roomId={candidateRoomId} />;
  }
  return <MainWorkspace />;
}

function MainWorkspace() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [appMode, setAppMode] = useState<AppMode>('chat');
  const [activeDrawer, setActiveDrawer] = useState<SidebarDrawerTab>(null);
  const [isOnline, setIsOnline] = useState(false);
  const [statusMsg, setStatusMsg] = useState('Đang kiểm tra kết nối...');
  const [inviteDraft, setInviteDraft] = useState<InterviewInviteDraft | null>(null);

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
            sessionId={chat.sessionId}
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
        ) : appMode === 'cv' ? (
          <CVScreeningView
            criteria={cv.criteria}
            batchResults={cv.batchResults}
            loading={cv.loading}
            onScreenBatch={cv.runBatchScreening}
            onScreenText={cv.runTextScreening}
            onInviteToInterview={(result: CVScreeningResult) => {
              setInviteDraft({
                candidate_name: result.candidate_info?.full_name || 'Ứng viên',
                candidate_email: result.candidate_info?.email || undefined,
                criteria: cv.criteria,
                cv_summary: result.executive_summary,
                initial_questions: result.interview_questions || [],
              });
              setAppMode('interview');
              setActiveDrawer(null);
            }}
          />
        ) : (
          <InterviewView
            defaultCriteria={cv.criteria}
            inviteDraft={inviteDraft}
            onClearInviteDraft={() => setInviteDraft(null)}
          />
        )}
      </main>
    </div>
  );
}
