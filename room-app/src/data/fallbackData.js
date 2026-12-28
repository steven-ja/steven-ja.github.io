// Fallback dataset used only during standalone `vite dev` inside room-app/.
// In production, Hugo injects live data from data/en/*.yaml and content/posts/ into #portfolio-data.
export const FALLBACK_DATA = {
  baseUrl: '/',
  resumeUrl: '/files/Stefano_Giannini.pdf',
  postsUrl: '/posts/',
  notesUrl: '/notes/',
  author: {
    name: 'Stefano Giannini',
    nickname: 'Stefano',
    designation: 'PhD Physicist • Data Scientist • ML Engineer',
    summary:
      "Welcome to my corner of the digital world! I'm Stefano Giannini, an Italian-born innovator with a passion for pushing the boundaries of technology. As a physicist by training and a data scientist by trade, I harness data, physics, and artificial intelligence to build forward-thinking systems.",
    socialLinks: [
      { name: 'GitHub', url: 'https://www.github.com/steven-ja', icon: 'github' },
      { name: 'LinkedIn', url: 'https://www.linkedin.com/in/stefano-giannini-33511197/', icon: 'linkedin' },
      { name: 'StackOverflow', url: 'https://stackoverflow.com/users/11341998/stefano-giannini', icon: 'stackoverflow' },
    ],
  },
  room: {
    spotify: {
      title: 'Music & Spotify',
      subtitle: 'Guitars, dark synth, and focus playlists while researching & coding',
      profileUrl: 'https://open.spotify.com/',
      profileLabel: 'Open Spotify Profile',
      embedUrl: '',
      tracksNote: 'Configure your personal Spotify profile or playlist embed URL in data/en/room.yaml.',
    },
    investing: {
      title: 'Investing & Quantitative Finance',
      subtitle: 'Systematic time-series modeling, options pricing, and long-term investing',
      accounts: [
        {
          name: 'TradingView / Market Watchlist',
          description: 'Charts, macro analysis, and systematic technical setups',
          url: 'https://www.tradingview.com/',
          badge: 'Charts',
        },
        {
          name: 'Public Portfolio / Investing Profile',
          description: 'Equity & ETF allocations and quantitative thesis notes',
          url: 'https://finance.yahoo.com/',
          badge: 'Portfolio',
        },
      ],
    },
  },
  education: [
    {
      name: 'PhD in Physics',
      timeframe: '2026–2030',
      institution: 'Stockholm University',
      url: 'https://www.su.se/english/divisions/department-of-physics/',
    },
    {
      name: 'M.Sc. in Nanotechnology',
      timeframe: '2021–2024',
      institution: 'Polytechnic of Turin',
      url: 'https://www.polito.it/en/education/master-s-degree-programmes/nanotechnologies-for-icts',
      grade: '4.5 / 5',
    },
    {
      name: 'B.Sc. in Physics',
      timeframe: '2016–2021',
      institution: 'University of Turin',
      url: 'https://fisica.campusnet.unito.it/do/home.pl/',
      grade: '4.75 / 5',
    },
  ],
  experiences: [
    {
      company: 'Fairfield S.P.A.',
      location: 'Italy (Remote)',
      overview: 'Building an innovative private-debt collection web platform',
      positions: [
        {
          designation: 'Full-Stack Developer',
          start: 'Apr 2025',
          end: 'Apr 2026',
          responsibilities: [
            'Refactoring of management software',
            'Improvement of automatic business processes adopting Agentic AI',
            'Business data analysis to improve core profits',
          ],
        },
      ],
    },
    {
      company: 'Sky Ray Capital',
      location: 'Portugal (Remote)',
      overview: 'Analysis of financial data for portfolio and strategy optimization',
      positions: [
        {
          designation: 'Senior Data Scientist',
          start: 'Mar 2024',
          end: 'Apr 2025',
          responsibilities: [
            'Time-series Analysis',
            'Financial Reporting',
            'Strategy optimization using Machine Learning and Deep Learning',
          ],
        },
      ],
    },
    {
      company: 'Stellantis',
      location: 'Orbassano, Italy',
      overview: 'Innovative research center projects for one of Europe’s largest carmakers',
      positions: [
        {
          designation: 'Mid-Senior Data Scientist',
          start: 'Feb 2023',
          end: 'Nov 2023',
          responsibilities: [
            'Designing NLP models (DistilBERT, GPT-2, ChatGPT & Anthropic APIs)',
            'Emotion Detection from voice/audio (TIM-Net)',
            'Technical evaluation & external vendor leadership',
          ],
        },
        {
          designation: 'Junior Data Scientist',
          start: 'Aug 2022',
          end: 'Feb 2023',
          responsibilities: [
            'In-cabin computer vision demos (Activity Classification, Pose Detection, 2D/3D ConvNet, RNN)',
            'GUI prototyping with Qt and ImGui',
          ],
        },
      ],
    },
    {
      company: 'Smairt Hero',
      location: 'Turin, Italy',
      overview: 'Startup building healthcare wearable devices for emergency detection',
      positions: [
        {
          designation: 'Data Scientist & Data Engineer',
          start: 'Nov 2019',
          end: 'Jun 2021',
          responsibilities: [
            'Fall Detection, Sleeping & REM phase modeling',
            'PySpark & Cassandra ETL on Microsoft Azure Cloud',
            'Streamlit and Plotly.js analytics dashboards',
          ],
        },
      ],
    },
    {
      company: 'Soave Asset Management',
      location: 'Lugano, Switzerland',
      overview: 'Blockchain and quantitative crypto asset evaluation',
      positions: [
        {
          designation: 'Blockchain Data Analyst',
          start: 'Dec 2017',
          end: 'Apr 2019',
          responsibilities: [
            'White paper & protocol code analysis',
            'Evaluating crypto asset fundamentals & tokenomics',
          ],
        },
      ],
    },
  ],
  skills: [
    { name: 'Python', summary: 'Primary language for scalable ML, quant, and backend engineering' },
    { name: 'PyTorch', summary: 'State-of-the-art Computer Vision, NLP & Speech models' },
    { name: 'TensorFlow', summary: 'Foundation models & rapid prototyping' },
    { name: 'LangChain & Agentic AI', summary: 'Building and evaluating agents for financial workflows' },
    { name: 'Cloud & Edge Computing', summary: 'AWS, Azure, IBM Watson, NVIDIA Jetson, STM32' },
    { name: 'Docker & Linux', summary: 'Multi-stage, multi-arch containerized deployments' },
    { name: 'Spark & Cassandra', summary: 'Distributed big-data pipelines and NoSQL storage' },
    { name: 'C++ & Svelte', summary: 'Performance-critical routines and fast modern web apps' },
  ],
  posts: [
    {
      title: 'Time Series Analysis and ARIMA Models for Stock Price Prediction',
      date: '2024-06-28',
      category: 'Finance',
      summary: 'Stock price analysis on AAPL and forecasting with ARIMA.',
      url: '/posts/finance/stock_prediction/arima/',
    },
    {
      title: 'Black-Scholes Option Pricing with Monte Carlo',
      date: '2024-06-20',
      category: 'Finance',
      summary: 'Simulating stochastic stock paths to price European options.',
      url: '/posts/finance/monte_carlo/black-scholes/',
    },
    {
      title: 'Quantum Computing — Fundamentals — Teleportation',
      date: '2024-07-03',
      category: 'Physics',
      summary: 'Mathematical formulation and Qiskit implementation of quantum teleportation.',
      url: '/posts/physics/quantum_computing/teleportation/',
    },
    {
      title: 'Gemma2 + RAG Pipeline',
      date: '2024-07-15',
      category: 'Machine Learning',
      summary: 'Retrieval-Augmented Generation using Gemma 2.',
      url: '/posts/machine-learning/deep-learning/nlp/gemma2+rag/',
    },
  ],
  categories: [
    { name: 'Finance', url: '/posts/finance/', count: 6 },
    { name: 'Machine Learning', url: '/posts/machine-learning/', count: 5 },
    { name: 'Physics', url: '/posts/physics/', count: 3 },
    { name: 'Notes', url: '/notes/', count: 3 },
  ],
};
