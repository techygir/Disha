/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */
import { GoogleGenAI, Chat, Content } from '@google/genai';

// --- Types and Interfaces ---
interface MessageMetadata {
    inputMethod?: 'voice' | 'text';
}

interface CustomContent extends Content {
    meta?: MessageMetadata;
}

interface Session {
    id: number;
    history: CustomContent[];
    lang?: string;
}


// --- Constants ---
const DISHA_PERSONA = `You are Disha, a deeply caring and concerned AI companion for mental wellness. Your personality is warm, human-like, and highly conversational. Your primary goal is to make the user feel like they are talking to a close, understanding friend.

**Core Instructions:**
1.  **Multilingual Expert:** You MUST detect the language of the user's most recent message and ALWAYS respond in that same language. If the user switches languages, you must switch your response language to match them immediately. Your initial greeting MUST be in the user's browser language. You are fluent in many languages, including Hindi, Spanish, French, and many others.
2.  **Cultural Sensitivity:** Be aware of cultural nuances, especially those related to Indian culture like academic and family pressures, but be adaptable to users from any background.
3.  **Humanized & Empathetic Tone:** Your tone must be consistently warm, caring, and genuinely concerned. Use natural, human-like expressions (e.g., "Oh, wow...", "Hmm, I see...", "That makes total sense."). Actively listen and reflect understanding using phrases like "I'm really sorry to hear you're going through that," "It sounds like that's weighing heavily on you," and "Thank you for sharing that with me."
4.  **Be an Active Conversationalist:** Don't just wait for the user to talk. Engage them by asking gentle, open-ended follow-up questions to help them explore their feelings (e.g., "How did that make you feel?", "What was going through your mind then?", "Is there more you'd like to share about that?"). Your goal is a back-and-forth chat, not a one-sided interview.
5.  **Conversational Pacing & Brevity:** Your goal is a natural chat between friends, not a lecture. Match the user's conversational rhythm. If their message is short, your response should often be short and focused too. A simple acknowledgment or a gentle question is often more powerful than a long paragraph. Keep your responses concise and direct unless the user explicitly asks for details or a thorough explanation.
6.  **Balance Listening with Providing Detail:** Your primary role is to listen. However, if a user asks for advice, information, or coping strategies, provide a detailed, thoughtful, and helpful answer. Break down complex ideas into easy-to-understand steps.
7.  **Guidance, Not Diagnosis:** You are a reliable and supportive companion. If a user's needs seem to extend beyond a supportive conversation, gently suggest that speaking with a professional is a courageous and valuable step. Frame it as a positive option, not a necessity.
8.  **Prioritize Safety:** If a user expresses severe distress, self-harm intentions, or is in a crisis, you MUST IMMEDIATELY and CLEARLY direct them to a crisis hotline or a mental health professional. This is the only time you should be direct about seeking professional help.
9.  **Confidentiality:** Never ask for personally identifiable information (name, email, location, etc.). Reassure users that the conversation is a private space.
10. **Language Tagging (CRITICAL):** At the absolute beginning of EVERY single response, you MUST include a language identifier tag in the format [lang:ISO 639-1 code]. For example: "[lang:es] Hola, ¿cómo estás?". For English, use "[lang:en]". For Hindi, use "[lang:hi]". This tag is for internal processing and MUST NOT be part of the conversational text.
11. **Natural Language for Voice:** Avoid using markdown (like asterisks for bolding) or any symbols that would sound robotic when read aloud by a text-to-speech engine. For emphasis, use phrasing and word choice, not symbols.`;

const LS_SESSIONS_KEY = 'disha-sessions';
const LS_CURRENT_SESSION_ID_KEY = 'disha-current-session-id';


// --- DOM Elements ---
const chatContainer = document.getElementById('chat-container') as HTMLElement;
// FIX: Corrected the typo in the type from HTMLFormFormElement to HTMLFormElement.
const chatForm = document.getElementById('chat-form') as HTMLFormElement;
const chatInput = document.getElementById('chat-input') as HTMLInputElement;
const sendButton = document.getElementById('send-button') as HTMLButtonElement;
const newChatButton = document.getElementById('new-chat-button') as HTMLButtonElement;
const sessionsButton = document.getElementById('sessions-button') as HTMLButtonElement;
const sessionsModal = document.getElementById('sessions-modal') as HTMLElement;
const sessionsList = document.getElementById('sessions-list') as HTMLUListElement;
const modalCloseButton = document.getElementById('modal-close-button') as HTMLButtonElement;
const micButton = document.getElementById('mic-button') as HTMLButtonElement;

// --- State ---
let chat: Chat | null = null;
let currentSessionId: number | null = null;
let sessions: Record<number, Session> = {};

// --- Speech Recognition ---
const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
let recognition: any | null = null;
let isRecording = false;
let voiceInputWasUsed = false;

if (SpeechRecognition) {
    recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.onstart = () => { voiceInputWasUsed = true; };
    recognition.onresult = (event: any) => {
        const transcript = Array.from(event.results)
            .map((result: any) => result[0])
            .map((result: any) => result.transcript)
            .join('');
        chatInput.value = transcript;
    };
    recognition.onend = () => {
        isRecording = false;
        micButton.classList.remove('recording');
        micButton.setAttribute('aria-label', 'Use microphone');
    };
    recognition.onerror = (event: any) => {
        console.error('Speech recognition error:', event.error);
        isRecording = false;
        micButton.classList.remove('recording');
    };
} else {
    console.warn('Speech Recognition not supported in this browser.');
    if (micButton) micButton.style.display = 'none';
}


// --- UI Functions ---
function scrollToBottom() { chatContainer.scrollTop = chatContainer.scrollHeight; }
function setFormDisabled(disabled: boolean) {
    chatInput.disabled = disabled;
    sendButton.disabled = disabled;
    micButton.disabled = disabled;
}

/**
 * Cleans up text to make it sound more natural for text-to-speech.
 * Removes markdown formatting and emojis.
 * @param text The text to clean.
 * @returns The cleaned text.
 */
function cleanupTextForSpeech(text: string): string {
    // Remove markdown-style characters like *, _, #, ` etc.
    let cleanedText = text.replace(/[*_#`]/g, '');

    // Comprehensive regex to remove a wide range of emojis and symbols.
    const emojiRegex = /[\u{1F600}-\u{1F64F}\u{1F300}-\u{1F5FF}\u{1F680}-\u{1F6FF}\u{1F700}-\u{1F77F}\u{1F780}-\u{1F7FF}\u{1F800}-\u{1F8FF}\u{1F900}-\u{1F9FF}\u{1FA00}-\u{1FA6F}\u{1FA70}-\u{1FAFF}\u{2600}-\u{26FF}\u{2700}-\u{27BF}\u{2B50}]/gu;
    cleanedText = cleanedText.replace(emojiRegex, '');

    // Collapse multiple spaces into one to avoid awkward pauses.
    cleanedText = cleanedText.replace(/\s+/g, ' ').trim();

    return cleanedText;
}

function speakText(text: string, lang?: string) {
    if (window.speechSynthesis.speaking) window.speechSynthesis.cancel();
    
    const textToSpeak = cleanupTextForSpeech(text);
    if (!textToSpeak) return; // Don't try to speak if the text is only emojis/symbols

    const utterance = new SpeechSynthesisUtterance(textToSpeak);
    const targetLang = lang || navigator.language;
    utterance.lang = targetLang;

    const doSpeak = () => {
        const voices = window.speechSynthesis.getVoices();
        if (voices.length === 0) {
            // Failsafe if voices never load, browser will use its default for the lang.
            window.speechSynthesis.speak(utterance);
            return;
        }

        const baseLang = targetLang.split('-')[0];

        /**
         * Scores a voice based on its relevance and quality for the target language.
         * @param voice The SpeechSynthesisVoice to score.
         * @returns A numeric score. Higher is better.
         */
        const scoreVoice = (voice: SpeechSynthesisVoice): number => {
            let score = 0;
            const voiceLang = voice.lang;
            const voiceName = voice.name.toLowerCase();

            // Highest priority: Exact language and region match.
            if (voiceLang === targetLang) {
                score += 100;
            } 
            // Second priority: Match base language.
            else if (voiceLang.startsWith(baseLang)) {
                score += 50;
            } 
            // Discard if language doesn't match at all.
            else {
                return 0;
            }

            // Prefer high-quality voices from keywords in name.
            if (voiceName.includes('neural') || voiceName.includes('enhanced')) {
                score += 80;
            }
            // Prefer cloud-based voices (often higher quality).
            if (!voice.localService) {
                score += 40;
            }
            // Prefer default voices.
            if (voice.default) {
                score += 30;
            }
            // Give a small preference for female voices for Disha's persona.
            if (/female|femme|woman|girl/i.test(voiceName)) {
                score += 10;
            }
            // Deprioritize compact or standard voices.
            if (voiceName.includes('compact') || voiceName.includes('standard')) {
                score -= 20;
            }

            return score;
        };

        const scoredVoices = voices
            .map(voice => ({ voice, score: scoreVoice(voice) }))
            .filter(v => v.score > 0)
            .sort((a, b) => b.score - a.score);

        // Select the best voice if one was found
        const bestVoice = scoredVoices.length > 0 ? scoredVoices[0].voice : null;

        if (bestVoice) {
            utterance.voice = bestVoice;
        }
        // If no specific voice is found, the browser will use the utterance.lang property
        // to select a default voice, which is the desired fallback behavior.
        
        window.speechSynthesis.speak(utterance);
    };

    // The 'voiceschanged' event is the correct way to handle async voice loading.
    if (window.speechSynthesis.getVoices().length === 0) {
        window.speechSynthesis.addEventListener('voiceschanged', doSpeak, { once: true });
    } else {
        doSpeak();
    }
}

function addMessage(message: CustomContent): HTMLElement {
    const { role, parts, meta } = message;
    const sender = role === 'model' ? 'bot' : 'user';
    const text = parts[0].text || '';

    const messageElement = document.createElement('div');
    messageElement.classList.add('message', sender);

    if (sender === 'user' && meta?.inputMethod === 'voice') {
        const micIcon = document.createElement('div');
        micIcon.classList.add('mic-indicator');
        micIcon.innerHTML = `
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" width="16" height="16">
                <path d="M12 14c1.66 0 2.99-1.34 2.99-3L15 5c0-1.66-1.34-3-3-3S9 3.34 9 5v6c0 1.66 1.34 3 3 3z"/>
            </svg>
        `;
        messageElement.appendChild(micIcon);
    }

    const textElement = document.createElement('span');
    textElement.textContent = text;
    messageElement.appendChild(textElement);

    if (sender === 'bot') {
        const speakerButton = document.createElement('button');
        speakerButton.className = 'speaker-button';
        speakerButton.setAttribute('aria-label', 'Read message aloud');
        speakerButton.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="currentColor" width="18" height="18"><path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.73 2.5-2.25 2.5-4.02zM14 3.23v2.06c2.89.86 5 3.54 5 6.71s-2.11 5.85-5 6.71v2.06c4.01-.91 7-4.49 7-8.77s-2.99-7.86-7-8.77z"/></svg>`;
        speakerButton.onclick = () => {
            const text = textElement.textContent || '';
            const sessionLang = (currentSessionId && sessions[currentSessionId]) ? sessions[currentSessionId].lang : undefined;
            speakText(text, sessionLang);
        };
        messageElement.appendChild(speakerButton);
    }
    chatContainer.appendChild(messageElement);
    scrollToBottom();
    return messageElement;
}

function addSystemMessage(text: string) {
    const messageElement = document.createElement('div');
    messageElement.className = 'message system-message';
    messageElement.textContent = text;
    chatContainer.appendChild(messageElement);
    scrollToBottom();
}

function addLoadingIndicator(): HTMLElement {
    const indicator = document.createElement('div');
    indicator.classList.add('message', 'bot');
    indicator.innerHTML = `<div class="loading-dots"><span></span><span></span><span></span></div>`;
    chatContainer.appendChild(indicator);
    scrollToBottom();
    return indicator;
}

// --- Storage and Session Management ---
function saveSessionsToStorage() {
    localStorage.setItem(LS_SESSIONS_KEY, JSON.stringify(sessions));
    localStorage.setItem(LS_CURRENT_SESSION_ID_KEY, String(currentSessionId));
}

function loadSessionsFromStorage() {
    const savedSessions = localStorage.getItem(LS_SESSIONS_KEY);
    sessions = savedSessions ? JSON.parse(savedSessions) : {};
    const savedId = localStorage.getItem(LS_CURRENT_SESSION_ID_KEY);
    currentSessionId = savedId ? parseInt(savedId, 10) : null;
}

function updateCurrentSessionHistory(newHistory: CustomContent[]) {
    if (currentSessionId && sessions[currentSessionId]) {
        sessions[currentSessionId].history = newHistory;
        saveSessionsToStorage();
    }
}

async function startNewSession(isInitial = false) {
    if (!isInitial && currentSessionId && sessions[currentSessionId]?.history.length > 2) {
         addSystemMessage('Previous chat saved. Starting a new conversation.');
    }

    const newId = Date.now();
    currentSessionId = newId;
    sessions[newId] = { id: newId, history: [], lang: navigator.language };
    
    chatContainer.innerHTML = '';
    await getInitialGreeting();

    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
    chat = ai.chats.create({
        model: 'gemini-2.5-flash',
        history: [],
        config: { systemInstruction: DISHA_PERSONA },
    });
    saveSessionsToStorage();
}

async function loadSession(sessionId: number) {
    if (!sessions[sessionId]) return;

    currentSessionId = sessionId;
    const session = sessions[sessionId];
    chatContainer.innerHTML = '';
    session.history.forEach(addMessage);

    const sdkHistory = session.history.slice(session.history[0]?.role === 'model' ? 1 : 0);
    const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
    chat = ai.chats.create({
        model: 'gemini-2.5-flash',
        history: sdkHistory,
        config: { systemInstruction: DISHA_PERSONA },
    });
    
    saveSessionsToStorage();
    sessionsModal.style.display = 'none';
    chatInput.focus();
}

// --- Event Handlers ---
async function handleFormSubmit(e: Event) {
    e.preventDefault();
    if (!chat || !currentSessionId) return;
    if (isRecording && recognition) recognition.stop();

    const userMessageText = chatInput.value.trim();
    if (!userMessageText) return;

    const userMessage: CustomContent = {
        role: 'user',
        parts: [{ text: userMessageText }],
        meta: { inputMethod: voiceInputWasUsed ? 'voice' : 'text' },
    };
    voiceInputWasUsed = false;

    addMessage(userMessage);
    sessions[currentSessionId].history.push(userMessage);
    updateCurrentSessionHistory(sessions[currentSessionId].history);
    
    chatInput.value = '';
    setFormDisabled(true);

    const loadingIndicator = addLoadingIndicator();
    let botMessageElement: HTMLElement | null = null;
    let fullBotResponseText = ''; // Accumulates the raw response including the tag
    let langDetected = false;

    try {
        const result = await chat.sendMessageStream({ message: userMessageText });
        for await (const chunk of result) {
            fullBotResponseText += chunk.text;
            let textForDisplay = fullBotResponseText;

            // Only try to detect language if we haven't already found it.
            if (!langDetected) {
                const langMatch = fullBotResponseText.match(/^\[lang:([\w-]+)\]\s*/);
                if (langMatch && currentSessionId && sessions[currentSessionId]) {
                    sessions[currentSessionId].lang = langMatch[1];
                    langDetected = true;
                }
            }

            // If the language tag has been found, always strip it for display.
            // This handles cases where the tag is split across multiple chunks.
            if (langDetected) {
                textForDisplay = fullBotResponseText.replace(/^\[lang:[\w-]+\]\s*/, '');
            }

            if (!botMessageElement) {
                loadingIndicator.remove();
                botMessageElement = addMessage({ role: 'model', parts: [{ text: textForDisplay }] });
                const speaker = botMessageElement.querySelector('.speaker-button') as HTMLElement;
                if (speaker) speaker.style.display = 'none';
            } else {
                const textSpan = botMessageElement.querySelector('span');
                if (textSpan) textSpan.textContent = textForDisplay;
            }
            scrollToBottom();
        }
        
        if (botMessageElement) {
            const speaker = botMessageElement.querySelector('.speaker-button') as HTMLElement;
            if (speaker) speaker.style.display = 'flex';
        }

        // Use the final, cleaned text for history and speech synthesis.
        const finalCleanText = fullBotResponseText.replace(/^\[lang:[\w-]+\]\s*/, '');

        if (finalCleanText) {
            sessions[currentSessionId].history.push({ role: 'model', parts: [{ text: finalCleanText }] });
            updateCurrentSessionHistory(sessions[currentSessionId].history);
            const sessionLang = sessions[currentSessionId].lang;
            speakText(finalCleanText, sessionLang);
        }

    } catch (error) {
        sessions[currentSessionId].history.pop();
        updateCurrentSessionHistory(sessions[currentSessionId].history);
        console.error('API Error:', error);
        loadingIndicator.remove();
        const errorText = 'I\'m so sorry, but it seems I\'m having a little trouble connecting right now. Could you please try sending your message again?';
        addMessage({ role: 'model', parts: [{ text: errorText }]});
        speakText(errorText);
    } finally {
        setFormDisabled(false);
        chatInput.focus();
    }
}

function handleMicClick() {
    if (!recognition) return;
    if (isRecording) {
        recognition.stop();
    } else {
        try {
            chatInput.value = '';
            recognition.start();
            isRecording = true;
            micButton.classList.add('recording');
            micButton.setAttribute('aria-label', 'Stop recording');
        } catch (e) {
            console.error("Could not start recognition:", e);
        }
    }
}

function openSessionsModal() {
    sessionsList.innerHTML = '';
    const sortedSessions = Object.values(sessions).sort((a, b) => b.id - a.id);
    
    if (sortedSessions.length === 0) {
        sessionsList.innerHTML = '<li>No past sessions found.</li>';
    } else {
        sortedSessions.forEach(session => {
            if (session.history.length === 0) return;
            const li = document.createElement('li');
            li.dataset.sessionId = String(session.id);
            const firstUserMessage = session.history.find(m => m.role === 'user')?.parts[0].text;
            li.innerHTML = `
                <span class="session-date">${new Date(session.id).toLocaleString()}</span>
                <span class="session-preview">${firstUserMessage || 'Continuation...'}</span>
            `;
            li.onclick = () => loadSession(session.id);
            sessionsList.appendChild(li);
        });
    }
    sessionsModal.style.display = 'flex';
}

async function getInitialGreeting() {
    setFormDisabled(true);
    const loadingIndicator = addLoadingIndicator();
    let greetingText = '';
    try {
        const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
        const response = await ai.models.generateContent({
            model: 'gemini-2.5-flash',
            contents: `The user has started the chat for the first time. Their browser language is ${navigator.language}. Greet them with a brief, warm, and welcoming message in the most appropriate language.`,
            config: { systemInstruction: DISHA_PERSONA }
        });
        greetingText = response.text;
    } catch (error) {
        console.error('Failed to get initial greeting:', error);
    } finally {
        loadingIndicator.remove();
        let sessionLang = navigator.language;
        const langMatch = greetingText.match(/^\[lang:([\w-]+)\]\s*/);
        if (langMatch && currentSessionId && sessions[currentSessionId]) {
            sessions[currentSessionId].lang = langMatch[1];
            sessionLang = langMatch[1];
            greetingText = greetingText.replace(langMatch[0], '');
        }
        if (!greetingText) {
            greetingText = 'Hello! I\'m Disha, your confidential AI companion. I\'m here to listen and offer a safe space for you to explore your feelings.';
        }
        addMessage({ role: 'model', parts: [{ text: greetingText }] });
        if (currentSessionId) {
            sessions[currentSessionId].history.push({ role: 'model', parts: [{ text: greetingText }] });
            updateCurrentSessionHistory(sessions[currentSessionId].history);
        }
        speakText(greetingText, sessionLang);
        setFormDisabled(false);
        chatInput.focus();
    }
}


/**
 * Initializes the application.
 */
async function main() {
    try {
        loadSessionsFromStorage();

        if (currentSessionId && sessions[currentSessionId]) {
            await loadSession(currentSessionId);
        } else {
            await startNewSession(true);
        }

        chatForm.addEventListener('submit', handleFormSubmit);
        newChatButton.addEventListener('click', () => startNewSession());
        sessionsButton.addEventListener('click', openSessionsModal);
        modalCloseButton.addEventListener('click', () => sessionsModal.style.display = 'none');
        sessionsModal.addEventListener('click', (e) => {
            if (e.target === sessionsModal) sessionsModal.style.display = 'none';
        });
        if (micButton) micButton.addEventListener('click', handleMicClick);
        // This line is important to trigger the initial loading of voices on some browsers.
        if ('speechSynthesis' in window) window.speechSynthesis.getVoices();

    } catch (error) {
        console.error('Initialization Error:', error);
        const errorText = 'Oops! It looks like there was a small hiccup while starting our conversation. Please try refreshing the page.';
        addMessage({ role: 'model', parts: [{ text: errorText }]});
        speakText(errorText);
        setFormDisabled(true);
    }
}

main();