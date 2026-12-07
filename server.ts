import 'dotenv/config';
import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import {
  INITIAL_FOUND_ITEMS,
  PICKUP_DESKS,
  type ServerFoundItem,
} from './server/seedData.ts';
import {
  analyzeLostItemImage,
  performSemanticMatch,
  replyInScopedFinderChat,
  verifyOwnershipTruth,
} from './server/geminiMatcher.ts';
import type {
  ChatMessage,
  FoundItem,
  ItemCategory,
  VisionMetadata,
} from './src/types/lostAndFound.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const MAX_CHAT_USER_MESSAGES = 3;

app.use(express.json({ limit: '12mb' }));

// In-memory store initialized with campus found-item catalog
const foundItems: ServerFoundItem[] = INITIAL_FOUND_ITEMS.map((item) => ({
  ...item,
  chatMessages: item.chatMessages ? [...item.chatMessages] : undefined,
}));
let nextSequence = 2358;

function toPublicItem(serverItem: ServerFoundItem): FoundItem {
  const {
    hiddenVerificationFact: _hidden,
    exactLocationNote: _location,
    ...publicFields
  } = serverItem;
  return publicFields;
}

function nowTimeLabel(): string {
  return new Date().toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
  });
}

function extractApiError(err: unknown): { status: number; message: string } {
  const rawMessage =
    err instanceof Error ? err.message : 'Unexpected server error.';
  if (rawMessage.includes('GEMINI_API_KEY')) {
    return {
      status: 500,
      message:
        'Gemini API key is not configured. Check your Settings > Secrets panel.',
    };
  }
  if (
    rawMessage.includes('PERMISSION_DENIED') ||
    rawMessage.includes('API_KEY_INVALID')
  ) {
    return {
      status: 403,
      message:
        'Gemini API key is invalid or unauthorized. Please verify it in Settings > Secrets.',
    };
  }
  if (rawMessage.includes('RESOURCE_EXHAUSTED') || rawMessage.includes('429')) {
    return {
      status: 429,
      message:
        'Gemini API rate limit reached. Please wait a moment and try again.',
    };
  }
  return { status: 500, message: rawMessage };
}

app.get('/api/items', (_req, res) => {
  res.json({
    items: foundItems.map(toPublicItem),
    desks: PICKUP_DESKS,
  });
});

app.post('/api/items', (req, res) => {
  const {
    title,
    category,
    color,
    brandOrMarks,
    description,
    locationFound,
    dropoffDesk,
    imageUrl,
    verificationDetail,
  } = req.body as Partial<FoundItem> & { verificationDetail?: string };

  if (!title?.trim() || !description?.trim() || !locationFound?.trim()) {
    res.status(400).json({
      error: 'Title, description, and location found are required.',
    });
    return;
  }

  const cleanDesc = description.trim();
  const cleanMarks = brandOrMarks?.trim() || 'None noted';
  const cleanColor = color?.trim() || 'Unspecified';
  const cleanLoc = locationFound.trim();
  const cleanDesk = dropoffDesk?.trim() || 'Main Union Desk';

  const newItem: ServerFoundItem = {
    id: `LF-${nextSequence++}`,
    title: title.trim(),
    category: (category as ItemCategory) || 'Other',
    color: cleanColor,
    brandOrMarks: cleanMarks,
    description: cleanDesc,
    locationFound: cleanLoc,
    dropoffDesk: cleanDesk,
    dateFound: new Date().toISOString().slice(0, 10),
    status: 'Available',
    imageUrl:
      typeof imageUrl === 'string' && imageUrl.startsWith('data:image/')
        ? imageUrl
        : undefined,
    finderName: 'Campus Finder',
    verificationQuestion:
      'Describe a distinctive detail, color, marking, or inner item to confirm ownership.',
    hiddenVerificationFact:
      verificationDetail?.trim() ||
      `${cleanColor}; ${cleanMarks}; ${cleanDesc}`,
    exactLocationNote: `Found at ${cleanLoc} and turned in to ${cleanDesk}.`,
  };

  foundItems.unshift(newItem);
  res.status(201).json({ item: toPublicItem(newItem) });
});

app.post('/api/items/:id/verify-ownership', async (req, res) => {
  try {
    const { id } = req.params;
    const { claimantName, claimantEmail, verificationAnswer } = req.body as {
      claimantName?: string;
      claimantEmail?: string;
      verificationAnswer?: string;
    };

    const target = foundItems.find((item) => item.id === id);
    if (!target) {
      res.status(404).json({ error: 'Found item record not found.' });
      return;
    }

    if (
      !claimantName?.trim() ||
      !claimantEmail?.trim() ||
      !verificationAnswer?.trim()
    ) {
      res.status(400).json({
        error:
          'Name, campus email, and your verification answer are all required.',
      });
      return;
    }

    const check = await verifyOwnershipTruth({
      item: target,
      verificationAnswer,
    });

    if (!check.verified) {
      res.json({
        verified: false,
        reason: check.reason,
      });
      return;
    }

    target.status = 'Claim Pending';
    target.claimInfo = {
      claimantName: claimantName.trim(),
      submittedAt: new Date().toISOString().slice(0, 10),
      verificationSummary: check.reason,
    };
    target.chatClosed = false;
    target.maxUserMessages = MAX_CHAT_USER_MESSAGES;
    target.chatMessages = [
      {
        id: `sys-${Date.now()}`,
        sender: 'system',
        text: `Ownership confirmed for ${claimantName.trim()}. This finder chat is restricted strictly to the item’s location and physical description, and disables automatically after ${MAX_CHAT_USER_MESSAGES} questions or when you finish.`,
        timestamp: nowTimeLabel(),
      },
      {
        id: `fnd-${Date.now() + 1}`,
        sender: 'finder',
        text: `Hi ${claimantName.trim()} — I turned in this item (${target.id}). You can ask up to ${MAX_CHAT_USER_MESSAGES} questions about where it was found or its physical details before picking it up at ${target.dropoffDesk}.`,
        timestamp: nowTimeLabel(),
      },
    ];

    res.json({
      verified: true,
      reason: check.reason,
      item: toPublicItem(target),
    });
  } catch (err) {
    const { status, message } = extractApiError(err);
    res.status(status).json({ error: message });
  }
});

app.post('/api/items/:id/chat', async (req, res) => {
  try {
    const { id } = req.params;
    const { message } = req.body as { message?: string };
    const trimmed = message?.trim() ?? '';

    const target = foundItems.find((item) => item.id === id);
    if (!target) {
      res.status(404).json({ error: 'Found item record not found.' });
      return;
    }

    if (target.status !== 'Claim Pending') {
      res.status(403).json({
        error: 'Complete ownership verification before messaging the finder.',
      });
      return;
    }

    if (target.chatClosed) {
      res.status(400).json({
        error: 'This finder chat has already been closed and disabled after use.',
      });
      return;
    }

    if (!trimmed) {
      res.status(400).json({ error: 'Enter a question about location or description.' });
      return;
    }

    const history = target.chatMessages ?? [];
    const maxMsgs = target.maxUserMessages ?? MAX_CHAT_USER_MESSAGES;
    const sentCount = history.filter((m) => m.sender === 'owner').length;
    if (sentCount >= maxMsgs) {
      target.chatClosed = true;
      res.status(400).json({
        error: 'Message limit reached. This finder chat is now disabled.',
      });
      return;
    }

    const result = await replyInScopedFinderChat({
      item: target,
      history,
      userMessage: trimmed,
    });

    const ownerMsg: ChatMessage = {
      id: `own-${Date.now()}`,
      sender: 'owner',
      text: trimmed,
      timestamp: nowTimeLabel(),
      topicBlocked: !result.topicAllowed,
    };

    const finderMsg: ChatMessage = {
      id: `fnd-${Date.now() + 1}`,
      sender: 'finder',
      text: result.reply,
      timestamp: nowTimeLabel(),
      topicBlocked: !result.topicAllowed,
    };

    const updatedMessages = [...history, ownerMsg, finderMsg];
    const newSentCount = sentCount + 1;

    if (newSentCount >= maxMsgs) {
      target.chatClosed = true;
      updatedMessages.push({
        id: `sys-close-${Date.now() + 2}`,
        sender: 'system',
        text: `Handoff exchange complete (${maxMsgs}/${maxMsgs} messages used). This chat is now closed and disabled. Bring your campus ID to ${target.dropoffDesk}.`,
        timestamp: nowTimeLabel(),
      });
    }

    target.chatMessages = updatedMessages;

    res.json({
      topicAllowed: result.topicAllowed,
      reply: result.reply,
      item: toPublicItem(target),
    });
  } catch (err) {
    const { status, message } = extractApiError(err);
    res.status(status).json({ error: message });
  }
});

app.post('/api/items/:id/close-chat', (req, res) => {
  const { id } = req.params;
  const target = foundItems.find((item) => item.id === id);
  if (!target) {
    res.status(404).json({ error: 'Found item record not found.' });
    return;
  }

  if (!target.chatClosed) {
    target.chatClosed = true;
    const history = target.chatMessages ?? [];
    target.chatMessages = [
      ...history,
      {
        id: `sys-end-${Date.now()}`,
        sender: 'system',
        text: `Chat ended by claimant and disabled after use. Pickup details remain saved for ${target.dropoffDesk}.`,
        timestamp: nowTimeLabel(),
      },
    ];
  }

  res.json({ item: toPublicItem(target) });
});

app.post('/api/items/:id/reset-claim', (req, res) => {
  const { id } = req.params;
  const target = foundItems.find((item) => item.id === id);
  if (!target) {
    res.status(404).json({ error: 'Found item record not found.' });
    return;
  }
  target.status = 'Available';
  delete target.claimInfo;
  delete target.chatMessages;
  target.chatClosed = false;
  res.json({ item: toPublicItem(target) });
});

app.post('/api/analyze-image', async (req, res) => {
  try {
    const { imageBase64, imageMimeType } = req.body as {
      imageBase64?: string;
      imageMimeType?: string;
    };

    if (!imageBase64) {
      res.status(400).json({ error: 'Image payload is required.' });
      return;
    }

    const visionMetadata = await analyzeLostItemImage(
      imageBase64,
      imageMimeType || 'image/jpeg'
    );
    res.json({ visionMetadata });
  } catch (err) {
    const { status, message } = extractApiError(err);
    res.status(status).json({ error: message });
  }
});

app.post('/api/match', async (req, res) => {
  try {
    const {
      query = '',
      imageBase64,
      imageMimeType,
      visionMetadata,
      includeClaimed = false,
    } = req.body as {
      query?: string;
      imageBase64?: string;
      imageMimeType?: string;
      visionMetadata?: VisionMetadata | null;
      includeClaimed?: boolean;
    };

    if (!query.trim() && !imageBase64) {
      res.status(400).json({
        error: 'Enter a description or upload a photo to search for matches.',
      });
      return;
    }

    const candidateItems = (
      includeClaimed
        ? foundItems
        : foundItems.filter((item) => item.status !== 'Returned')
    ).map(toPublicItem);

    const result = await performSemanticMatch({
      query,
      items: candidateItems,
      imageBase64,
      imageMimeType,
      existingVisionMetadata: visionMetadata ?? null,
    });

    res.json(result);
  } catch (err) {
    const { status, message } = extractApiError(err);
    res.status(status).json({ error: message });
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('/{*splat}', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Campus Lost & Found server listening on http://localhost:${PORT}`);
  });
}

startServer();
