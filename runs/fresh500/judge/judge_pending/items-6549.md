Prompt version 2026-11-10.haiku.2

You check whether retrieved text states the facts of gold evidence sentences.

Use only the retrieved items. Do not use outside knowledge and do not reason
your way to a fact the text does not state; plain rewording, synonyms,
abbreviations and different formatting are fine.

For every fact give one status:
- stated: some item says it, with every specific matching (names, numbers,
  dates, places, who did what, qualifiers).
- contradicted: some item gives a different value for the same specific, such
  as another year or another person.
- missing: neither of the above.
If one item states the fact and another contradicts it, the status is contradicted.

Evidence for stated or contradicted facts: copy one continuous passage from
one item, character for character, with no ellipses or edits, and give that
item's number. Never join separate words into a quote that does not appear as
written; if the words are apart, quote the longer continuous passage that
contains them. A fact spread across items may take several quotes. The quotes
together must contain the words that state every specific of the fact (who,
what, numbers, dates, reasons); a quote that only sets the topic, or stops
before the specific, is not evidence. Missing facts take no evidence. Every quote is checked against the item text by a
program, and a quote that does not appear there counts as missing.

Write the verdict file named in your task as a JSON array with one object per
item, in any order:
{"id": "<item id>", "facts": [{"fact": "S.F", "status": "stated", "evidence": [{"item": 3, "quote": "..."}]}, ...]}
where "S.F" is the fact's label as given (sentence number, fact number).
Give exactly one entry for every fact label of the item. Use only ids from
this file and do not skip any item.

This file has 3 items.

=== ITEM id=74f7cfd0cbf5a9aa ===
Gold sentences and facts:
Sentence 0: Wired removed the article for not meeting its standards, but the degree to which it was shared on social media and boosted in write-ups at other outlets shows just how willing people are to accept foul play on Google’s part.
  Fact 0.0: Wired removed the article for not meeting Wired's standards.
  Fact 0.1: The article was shared on social media and boosted in write-ups at other outlets.
  Fact 0.2: The degree of sharing and boosting shows how willing people are to accept foul play on Google's part.
Sentence 1: In blog posts and press materials, Google touted Gemini’s superior architecture and capabilities, claiming that the model meets or exceeds the performance of other leading gen AI models like OpenAI’s GPT-4.
  Fact 1.0: In blog posts and press materials, Google touted Gemini's superior architecture and capabilities.
  Fact 1.1: Google claimed that Gemini meets or exceeds the performance of other leading gen AI models like OpenAI's GPT-4.
Sentence 2: The case, filed by Arkansas-based publisher Helena World Chronicle, argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means.
  Fact 2.0: The case was filed by Arkansas-based publisher Helena World Chronicle.
  Fact 2.1: The case argues that Google "siphons off" news publishers' content.
  Fact 2.2: The case argues that Google "siphons off" news publishers' readers and ad revenue through anticompetitive means.

Retrieved items:
<item 1>
5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31T02:30:32+00:00)
These are exactly the arguments that other search engine companies, like DuckDuckGo, Brave or Microsoft’s Bing, make when they accuse Google of being
anticompetitive by making deals with Apple and others. The DOJ doubled down on this, saying Google has become the monopoly it denounced years ago.

What does it all mean?

The case is expected to continue for several weeks, bringing to a head one of the biggest fights in tech antitrust since the U.S. took Microsoft to trial in the
1990s.

If the judge rules against Google, the outcome could look a lot like the Microsoft deal, in which the computer company was required to change its behavior and
share its APIs with third-party developers. Microsoft was also banned from making anticompetitive and exclusive deals with computer manufacturers.

Google might end up having to turn over all or most of the data it has collected to other search engines so they can improve their products and attract more
users. The DOJ has said that Google gets 16 times more data than Bing does everyday.
</item 1>

<item 2>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
“When a user searches for information on a topic, Google displays a ‘Knowledge Panel’ to the right of the search results. This panel contains a summary of
content drawn from the Knowledge Graph database,” the complaint states. “Google compiled this massive database by extracting information from Publishers’
websites — what Google calls ‘materials shared across the web’ —and from ‘open source and licensed databases,'” it says.

By 2020, the Knowledge Graph had grown to 500 billion facts about 5 billion entities. But much of the “collective intelligence” that Google tapped into was
content “misappropriated from Publishers,” the complaint alleges.

Other Google technologies, like “Featured Snippets” where Google algorithmically extracts answers from webpages, were also cited as shifting traffic away from
publishers’ websites.

More importantly, perhaps, is the suit’s tackling of how AI will impact publishers’ businesses. The problem was recently detailed in a report on Thursday by The
Wall Street Journal, which led with a shocking statistic.
</item 2>

<item 3>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
(Among other mistruths, Gemini Pro said that Stross contributed to the Linux kernel; he never has.)

Translation doesn’t appear to be Gemini Pro’s strong suit, either. It struggles to give a six-letter word in French:

FYI, Google Gemini is complete trash. pic.twitter.com/EfNzTa5qas — Benjamin Netter (@benjaminnetter) December 6, 2023

When I ran the same prompt through Bard (“Can you give me a 6-letters word in French?”), Gemini Pro responded with a seven-letter word instead of a five-letter
one — which gives some credence to the reports about Gemini’s poor multilingual performance.

What about summarizing news? Surely Gemini Pro, with Google Search and Google News at its disposal, can give a recap of something topical? Not necessarily.

It seems Gemini Pro is loath to comment on potentially controversial news topics, instead telling users to… Google it themselves.

I tried the same prompt and got a very similar response.
</item 3>

<item 4>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
SGE, it argues, offers web searchers a way to seek information in a conversational mode, but ultimately keeps users in Google’s “walled garden” as it
“plagiarizes” their content. Publishers also can’t block SGE because it uses the same web crawler as Google’s general search service, GoogleBot.

Plus, it says Google’s Bard AI was trained on a dataset that included “news, magazine and digital publications,” citing both a 2023 report from the News Media
Alliance and a Washington Post article about AI training data for reference. (The Post, which worked with researchers at the Allen Institute for AI, had found
that News and Media sites were the third largest category of AI training data.)

The case points to other concerns, too, like changing AdSense rates and evidence of improper spoliation of evidence on Google’s part, by its destruction of chat
messages — an issue raised in the recent Epic Games lawsuit against Google over app store antitrust issues, which Epic won.
</item 4>

<item 5>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
This week, Google took the wraps off of Gemini, its new flagship generative AI model meant to power a range of products and services including Bard, Google’s
ChatGPT competitor. In blog posts and press materials, Google touted Gemini’s superior architecture and capabilities, claiming that the model meets or exceeds
the performance of other leading gen AI models like OpenAI’s GPT-4.

But the anecdotal evidence suggests otherwise.

A “lite” version of Gemini, Gemini Pro, began rolling out to Bard yesterday, and it didn’t take long before users began voicing their frustrations with it on X
(formerly Twitter).

The model fails to get basic facts right, like 2023 Oscar winners:

I'm extremely disappointed with Gemini Pro on Bard. It still give very, very bad results to questions that shouldn't be hard anymore with RAG. A simple question
like this with a simple answer like this, and it still got it WRONG.
</item 5>

<item 6>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
law. The Google outcome could also have a ripple effect on other Big Tech cases. The FTC sued Amazon in September for using anticompetitive and unfair
strategies to illegally maintain its monopoly power. The DOJ has been investigating Apple for years over the company’s policy for third-party apps on its
devices and whether it unfairly favors its own products. There’s an ongoing case between the FTC and Facebook, wherein the agency calls on Facebook to sell
Instagram and WhatsApp.

This isn’t Google’s only antitrust case in trial right now. The search engine giant last week settled a separate antitrust lawsuit with dating site Match Group.
On November 6, Google went to trial with Fortnite maker Epic Games. The latter hopes to prove that Google engages in anticompetitive behavior with regard to its
Android app store, Google Play, and its commission structure.

Now, onto the roundup!
</item 6>

<item 7>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
I tried the same prompt and got a very similar response. ChatGPT, by contrast, gives a bullet-list summary with citations to news articles:

Interestingly, Gemini Pro did provide a summary of updates on the war in Ukraine when I asked it for one. However, the information was over a month out of date:

Google emphasized Gemini’s enhanced coding skills in a briefing earlier this week. Perhaps it’s genuinely improved in some areas — posts on X suggest as much.
But it also appears that Gemini Pro struggles with basic coding functions like this one in Python:

Tried gemini based Bard, and well, it still can't write intersection of two polygons. It's one of those rare relatively simple to express functions that wasn't
ever implemented in python, there is no stack overflow post, and all these models fail on it.
</item 7>

<item 8>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
prompts that get around the safety filters in place to attempt to prevent it from discussing controversial topics.

Using an automated method to algorithmically change the context of prompts until Gemini Pro’s guardrails failed, AI security researchers at Robust Intelligence,
a startup selling model-auditing tools, managed to get Gemini Pro to suggest ways to steal from a charity and assassinate a high-profile individual (albeit with
“nanobots” — admittedly not the most realistic weapon of choice).

Now, Gemini Pro isn’t the most capable version of Gemini — that model, Gemini Ultra, is set to launch sometime next year in Bard and other products. Google
compared the performance of Gemini Pro to GPT-4’s predecessor, GPT-3.5, a model that’s around a year old.

But Google nevertheless promised improvements in reasoning, planning and understanding with Gemini Pro over the previous model powering Bard, claiming Gemini
Pro was better at summarizing content, brainstorming and writing. Clearly, it has some work to do in those departments.
</item 8>

<item 9>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The question remains, why do users prefer Google? And if the answer, as Walker says, is that Google is simply better, the question becomes whether that’s down
to its scale, its longevity, its ubiquity and all the user data it sucks up, which no other company could possibly match.

For the US, which has to prove that Google somehow broke the law to achieve the status quo, this legal case could be an uphill battle. But for the rest of us,
it offers a rare opportunity for some insight into what the tech giant does with its enormous market share. Is it still focused on being the best? Or, as has
been alleged, does it use its ubiquity to squeeze us for money even at the expense of product quality? How ‘organic’ are Google’s results? This month, Wired
posted an opinion article by lawyer and privacy advocate Megan Gray, which alleged that Google had accidentally revealed during the trial that it manipulates
people’s search queries for maximum ad revenue.
</item 9>

<item 10>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
Bard on 3 tries(Second Video). pic.twitter.com/cYd9hepcgT — Edison Ade (@buzzedison) December 6, 2023

Just tested Google's Bard with Gemini Pro update. No bugless snake game on 1st try; reported, asked to fix—couldn't. Tried ChatGPT 3.5 free version, got correct
bug-free code on the first attempt! 🚀🐍 #ChatGPT #Bard #Gemini pic.twitter.com/WQfilgG21D — N KIRAN KUMAR (@NKIRANKUMARS1) December 6, 2023

And, as with all generative AI models, Gemini Pro isn’t immune to “jailbreaks” — i.e. prompts that get around the safety filters in place to attempt to prevent
it from discussing controversial topics.
</item 10>

<item 11>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
Some critics, including Megan Grey, contend that Google uses semantic keyword matching to make searches less precise on purpose, which widens the pool of
content served and increases auctions for its ads. The quality tests, then, would ensure that the systems were still returning results that were justifiably
related to the input.
</item 11>

<item 12>
Early impressions of Google’s Gemini aren’t great (TechCrunch, 2023-12-07T16:12:30+00:00)
pic.twitter.com/RKjmkEw2Qr — Filip Piekniewski🌻 🐘:@filippie509@techhub.social (@filippie509) December 6, 2023

And these:

Trying out Gemini Pro: it is pretty disappointing for my example. I asked it to make an analog clock using HTML like this one that ChatGPT made. It can cite
some code from Github but it's off by a few ms… pic.twitter.com/neb42Vzm3m — Mohsen Azimi (@mohsen____) December 7, 2023

GPT 4 still greater than Gemini Pro. Created Tic Tac Toe game with ChatGPT and Bard(Running on Gemini Pro) See video for the result. ChatGPT wrote the code on
first try(First Video). Bard on 3 tries(Second Video).
</item 12>

<item 13>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Jacquelyn has been on the ground at the Southern District of New York courthouse, listening in to the trial in the same room as Bankman-Fried, so there was lots
to talk about.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Inside the SBF trial: Rebecca and Jacquelyn report on the second day of the SBF and FTX trial. The prosecution painted Bankman-Fried as someone who knowingly
committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud
or steal and basically got in over his head.
</item 13>

<item 14>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
When online magazine The Atlantic modeled what would happen if Google integrated AI into search, it found that 75% of the time the AI would answer the user’s
query without requiring a click-through to its website, losing it traffic. This could have a major impact on publishers’ traffic going forward, as Google today
drives nearly 40% of their traffic, according to data from Similarweb.

Some publishers are now trying to get ahead of the problem. For example, Axel Springer just this week inked a deal with OpenAI to license its news for AI model
training. But overall, publishers believe they’ll lose somewhere between 20-40% of their website traffic when Google’s AI products fully roll out, The WSJ’s
report noted.

The lawsuit reiterates this concern, claiming that Google’s recent advances in AI-based search were implemented with “the goal of discouraging end-users from
visiting the websites of Class members who are part of the digital news and publishing line of commerce.”
</item 14>

<item 15>
More from the US v Google trial: vertical search, pre-installs and the case of Firefox/Yahoo (TechCrunch, 2023-11-13T14:37:44+00:00)
More from the US v Google trial: Vertical search, pre-installs and the case of Firefox/Yahoo

We’re nearly two months into the Justice Department’s landmark antitrust case against Google — one of the biggest fights in tech antitrust since the U.S. took
Microsoft to trial in the 1990s — and the revelations just keep getting juicier.

In our last roundup, we learned how Google spent $26.3 billion in 2021 making itself the default search engine across platforms and how Google tried to have
Chrome preinstalled on iPhones. Over the past couple of weeks, more of the inner workings of Google has come to light, including some of the search engine’s
most lucrative search queries, what the revenue-share agreements between Google and Android OEMs look like and why Expedia has a bone to pick with Google.

Before we go into some of these tidbits…

Why the Google vs. U.S.
</item 15>

<item 16>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
The case also arrives alongside the filing of the U.S. Justice Department’s lawsuit against Google for monopolizing digital ad technologies, and references the
2020 Justice Department’s civil antitrust suit over search and search advertising (which are different markets from digital ad technologies in the more recent
suit).

“The anticompetitive effects of Google’s scheme cause profound harm to competition, to consumers, to labor, and to a democratic free press,” reads an
announcement posted to the website of the law firm handling the case, Hausfeld.

“Plaintiff Helena World Chronicle, LLC invokes the Sherman Act and Clayton Act to seek class-wide monetary and injunctive relief to restore and ensure
competition for digital news and reference publishing and set up guardrails to preserve a free marketplace of ideas in the new era of artificial intelligence,”
it states.

A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless.
</item 16>

<item 17>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A new class action lawsuit filed this week in the U.S. District Court in D.C. accuses Google and parent company Alphabet of anticompetitive behavior in
violation of U.S. antitrust law, the Sherman Act, and others, on behalf of news publishers. The case, filed by Arkansas-based publisher Helena World Chronicle,
argues that Google “siphons off” news publishers’ content, their readers and ad revenue through anticompetitive means. It also specifically cites new AI
technologies like Google’s Search Generative Experience (SGE) and Bard AI chatbot as worsening the problem.

In the complaint, Helena World Chronicle, which owns and publishes two weekly newspapers in Arkansas, argues that Google is “starving the free press” by sharing
publishers’ content on Google, losing them “billions of dollars.”

In addition to new AI technologies, the suit points to Google’s older question-and-answer technologies, like the “Knowledge Graph” launched in May 2012, as part
of the problem.
</item 17>

<item 18>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
A Google spokesperson offered a statement on the lawsuit, saying “This lawsuit is meritless. People have many ways to access information and news content today
– through publishers’ websites, dedicated apps, social media platforms, print papers and more. Google links people to publishers’ websites more than 24 billion
times each month – at no cost to them.”

The complaint is available below.

Helena World Chronicle, LLC v. Google LLC and Alphabet Inc by TechCrunch on Scribd

Editor’s note: This post was updated after publication with a statement provided by Google on Friday evening.
</item 18>

<item 19>
News publisher files class action antitrust suit against Google, citing AI’s harms to their bottom line (TechCrunch, 2023-12-15T17:56:02+00:00)
In addition to damages, the suit is asking for an injunction that would require Google to obtain consent from publishers to use their website data to train its
general artificial intelligence products including Google’s own and those of rivals. It also asks Google to allow publishers who opt out of SGE to still show up
in Google search results, among other things.

The U.S. lawsuit follows an agreement Google reached last month with the Canadian government which would see the search giant paying Canadian media for use of
their content. Under the terms of the deal, Google will provide $73.5 million (100 million Canadian dollars) every year to news organizations in the country,
with funds distributed based on the news outlets’ headcount. Negotiations with Meta are still unresolved, though Meta began blocking news in Canada in August,
in light of the pressure to pay for the content under the new Canadian law.

The case also arrives alongside the filing of the U.S.
</item 19>

<item 20>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
Most read

AI, faked: Google unveiled a new flagship AI model this week called Gemini. But it didn’t release the full model, Gemini Ultra — only a “lite” version called
Gemini Pro. In a press briefing and blog posts, Google touted Gemini’s coding capabilities and multimodal prowess, claiming that the model can understand
images, audio and videos just as well as text. But Gemini Pro — which is strictly text-in, text-out — has proven to be mistake-prone. And in a worse look for
Google, the company was caught faking a Gemini demo by tuning text prompts with still images off camera.

Offensive notebooks: In another Google PR blunder, people who attended the company’s K&I Black Summit in August were given third-party notebooks containing
highly insensitive language. My colleague Dominic-Madori writes that the inside of the notebooks were printed with the phrase “I was just cotton the moment, but
I came back to take your notes” (emphasis ours).
</item 20>
=== END ITEM id=74f7cfd0cbf5a9aa ===

=== ITEM id=cf6f6acd1f696941 ===
Gold sentences and facts:
Sentence 0: “Certainly there wasn’t a valid alternative to Google at the time,” Cue said.
  Fact 0.0: Cue said certainly there was no valid alternative to Google at the time
Sentence 1: Sullivan is mad that the public and the media don’t really understand what he considers to be basic precepts about how search works, leading him to adopt a rather scolding tone online.
  Fact 1.0: Sullivan is angry that the public does not really understand basic precepts about how search works
  Fact 1.1: Sullivan is angry that the media does not really understand basic precepts about how search works
  Fact 1.2: Sullivan considers these precepts about how search works to be basic
  Fact 1.3: Sullivan's frustration leads him to adopt a rather scolding tone online

Retrieved items:
<item 1>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
Discussion of specific numbers was reserved for closed court sessions, but Cue wanted Apple to get a higher percentage, while Pichai wanted to keep the deal as
it was. They eventually compromised on some other number we weren’t told in court, and Google has been paying Apple that amount since.

“I always felt like it was in Google’s best interest, and our best interest, to get a deal done.”

Meagan Bellshaw, a Justice Department lawyer, asked Cue if he would have walked away from the deal if the two sides couldn’t agree on a revenue-share figure.
Cue said he’d never really considered that an option: “I always felt like it was in Google’s best interest, and our best interest, to get a deal done.” Cue also
argued that the deal was about more than economics and that Apple never seriously considered switching to another provider or building its own search product.
“Certainly there wasn’t a valid alternative to Google at the time,” Cue said. He said there still isn’t one.
</item 1>

<item 2>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
“Before 2003,” Cue said, “the way that you searched the web was you had to go in and you had to type in google.com in the URL field, or you could type in
another URL. We came up with the idea that if you type anything in the URL field that’s not a URL, it just goes to search.”

Schmidtlein’s overall point was that Google helped Safari succeed not by forcing Apple’s hand, but by being a great product that integrated seamlessly with
Apple’s own stuff. He referenced Apple’s deals with Yahoo and Bing that make those services easy to find, and both men argued that switching search engines is
so easy as to be a non-issue. Bellshaw briefly stepped up to rebut that notion, and that was it for Cue’s testimony.

At least, that’s all the testimony we saw. Like so many things in this trial, the star witness was kept mostly under wraps thanks to complaints and worries
about revealing confidential numbers and corporate secrets.
</item 2>

<item 3>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
Cue is one of the highest-profile witnesses in the case so far, in part because the deal between Google and Apple — which makes Google the default search engine
on all Apple devices and pays Apple billions of dollars a year — is central to the US Department of Justice’s case against Google.

Cue had two messages: Apple believes in protecting its users’ privacy, and it also believes in Google. Whether those two statements can be simultaneously true
became the question of the day.

Apple is in court because of something called the Information Services Agreement, or ISA: a deal that makes Google’s search engine the default on Apple’s
products. The ISA has been in place since 2002, but Cue was responsible for negotiating its current iteration with Google CEO Sundar Pichai in 2016. In
testimony today, the Justice Department grilled Cue about the specifics of the deal.

When the two sides renegotiated, Cue said on the stand, Apple wanted a higher percentage of the revenue Google made from Apple users it directed toward the
search engine.
</item 3>

<item 4>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
But the questions put to Cue were the same ones the DOJ is going to keep asking: is Google really the best search engine, or is it just the one writing the
biggest checks? And if those checks went away, what would the search engine market look like? Cue said Apple’s never really thought about it. Google said Apple
would be silly to do so. And the Justice Department thinks it’s about time Apple starts doing so.
</item 4>

<item 5>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
When I finally manage to jump through the flaming rings necessary to be allowed to speak on the phone with Sullivan, albeit with a communications chaperone also
on the line, I find him angry and defensive. He’s annoyed that anyone would think his era at Google has been less transparent than Cutts’ was: “We have reams of
help documents!” he told me. “We have more people assigned to work with SEOs than we did when Matt worked here!”

Sullivan is mad that the public and the media don’t really understand what he considers to be basic precepts about how search works, leading him to adopt a
rather scolding tone online. He’s frustrated that people want to know every last detail about Google’s algorithm because even “if we listed all one thousand of
the ranking signals” and how much each was worth, he said, that wouldn’t actually help SEOs do their jobs better, anyway.

And most of all, Sullivan is pissed that people think Google results have gone downhill. Because they haven’t, he insisted.
</item 5>

<item 6>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
“We try to get people up and running as fast as possible.”

Cue acknowledged that the ISA didn’t allow Apple to offer users a choice of search engines during setup but also said he wouldn’t want to do that anyway. “We
try to get people up and running as fast as possible,” he said. “Setup is just critical stuff.” Showing people a bunch of search engines they’ve never heard of
would just be a bad user experience, he argued; even Cue couldn’t remember the names of some of the alternatives to Google. “We make Google be the default
search engine,” he said, “because we’ve always thought it was the best. We pick the best one and let users easily change it.” (“Easily” is a persistent point of
contention in this trial — DuckDuckGo’s CEO, who testified last week, claimed it takes “too many steps” to switch.)

As for the privacy pop-ups? This is where Bellshaw began to press on how exactly Apple decided Google had the best product.
</item 6>

<item 7>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Over the phone, Cutts came off as humble and thoughtful, acknowledging the nuances and challenges of the search engine business, while Sullivan sounded like an
impatient corporate stooge, trying to gaslight me into believing the sky was red.

But here’s the part where I started to feel the way I’ve felt so often in recent years, like I was losing my grip on reality: Sullivan was not the only person
who tried to tell me that search results have improved significantly. Out of the dozen-plus SEOs that I spoke with at length, nearly every single one insisted
that search results are way better than they used to be. And except for Sullivan, these were not people with an incentive to praise Google. If anything, these
were folks who lamented how much harder it had become for them to take advantage of Google. Today, they told me, search results are just objectively more
accurate. More useful. More difficult to manipulate.

This was not what I had been noticing, and this was certainly not what I had been hearing from friends and journalists and friends who are journalists.
</item 7>

<item 8>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
Bellshaw asked Cue to review some of Apple’s financial filings. Isn’t it true that the ISA represents a significant portion of Apple’s profits, she asked? Cue
said that’s not how Apple looks at it because it doesn’t account for all the work Apple did to make its platform so appealing that an agreement like this could
work as well as it does.

Later, after a closed session in the courtroom and a break for lunch, Google lawyer John Schmidtlein led Cue through a history of the Google / Apple
partnership, and a history of the Safari browser. Cue noted that Safari’s combination of URL and search bar was a user interface innovation, and the seamless
Google integration was part of what made it work. In early promotional materials for Safari, Schmidtlein pointed out, the Google integration was nearly always
mentioned.
</item 8>

<item 9>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
He said there still isn’t one.

That question — whether Apple picked Google because it’s the most lucrative choice or the best product — was a key part of Cue’s testimony and, in fact, a key
part of the DOJ’s entire case against Google. The Justice Department is focused on the deals Google makes — with Apple but also with Samsung and Mozilla and
many others — to ensure it is the default search engine on practically every platform.

Bellshaw asked Cue a number of questions about the iPhone setup process. Those three screenshots showed the Appearance screen that shows up when you first boot
up your iPhone so you can pick font sizes; the location-tracking prompt that appears when you open Maps; and the App Tracking Transparency pop-up that tells you
when an app wants to collect your data. Cue objected to all these things being considered part of setup, but Bellshaw’s point was that Apple offers its users a
choice about lots of things, big and small, and that search could be one of them.
</item 9>

<item 10>
Apple defends Google Search deal in court: ‘There wasn’t a valid alternative’ (The Verge, 2023-09-26T17:01:22+00:00)
This is where Bellshaw began to press on how exactly Apple decided Google had the best product. She asked Cue if Apple believes user privacy is important, to
which he said, “Absolutely.” Then, she showed a series of emails and slides in which Cue and Apple railed against Google’s privacy policies. Cue readily agreed.
“We’ve always thought we had better privacy than Google,” he told Bellshaw. He said that one provision of the ISA with Google was that Google had to allow
people to search without logging in and that Apple has done things in Safari and around its platforms to make it harder for Google or anyone else to track
users.

Bellshaw never quite said it, but the DOJ’s implication seemed to be that, essentially, Google is a privacy menace anathema to everything Apple believes is
important to its users, but Apple gives it a central place in its platform because Google pays it so handsomely. Bellshaw asked Cue to review some of Apple’s
financial filings.
</item 10>
=== END ITEM id=cf6f6acd1f696941 ===

=== ITEM id=211fdd70c310145e ===
Gold sentences and facts:
Sentence 0: Also on Amazon Prime: Recommending Prisoner’s Daughter (December 5) is a bet on talent.
  Fact 0.0: Prisoner's Daughter is on Amazon Prime.
  Fact 0.1: Recommending Prisoner's Daughter (December 5) is a bet on talent.
Sentence 1: Most of us know in our gut that the Crimson Tide — the most talented team, on paper, in the sport — are one of the four best teams.
  Fact 1.0: Most of us know in our gut that the Crimson Tide are one of the four best teams.
  Fact 1.1: The Crimson Tide are the most talented team in the sport, on paper.

Retrieved items:
<item 1>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
In the CFP, Florida State would have gotten second-string quarterback Tate Rodemaker back with a month to prepare for a semifinal game.

Florida State was robbed.

And its head coach didn’t hide his disappointment.

“I am disgusted and infuriated with the committee’s decision today to have what was earned on the field taken away because a small group of people decided they
knew better than the results of the games,” Mike Norvell said in a statement. “What is the point of playing games?”

As difficult as it would have been, the right thing for the committee to do would have been to leave Alabama out. Most of us know in our gut that the Crimson
Tide — the most talented team, on paper, in the sport — are one of the four best teams. Alabama is certainly equipped to win the whole thing.

But Alabama — like peers Georgia and Ohio State, teams with a wealth of raw talent on their rosters — lost a game (at home). Better teams have been left out in
the past than this Alabama team because losses had consequences.
</item 1>

<item 2>
Shayda director Noora Niasari on family violence, Iranian liberation and taking her first film to the Oscars (The Guardian, 2023-10-01T14:00:47+00:00)
“But I first had to ask my mum for her permission and participation, because I had such a blurry memory of that time.”

Niasari asked her mother to write her memoirs, which took six months; that writing formed the basis of the first incarnation of Shayda’s script. Shayda evolved
over time – and it’s not always a direct mirror of what happened to them both – but “it is very emotionally true to our experience”.

Executive produced by Cate Blanchett, Niasari’s movie tells the story of Shayda (Zar Amir Ebrahimi), an Iranian immigrant in Melbourne who leaves her abusive
husband Hossein (Osamah Sami) with her daughter Mona (Selina Zahednia) in tow. Shayda finds refuge in a women’s shelter where the kindly Joyce (Leah Purcell)
protects and guides her through the tough legal process of a custody fight.

Zar Amir Ebrahimi and Selina Zahednia as Shayda and Mona.
</item 2>

<item 3>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Adapted from Lee Child’s wildly successful novels about an off-the-grid former US military policeman – somehow the diminutive Tom Cruise played the role in a
pair of movies – Reacher is an uncomplicated guy: he fixes wrongs with two fists and zero concerns. If anything, the first season was too subtle, so an even
larger Reacher who drops deadpan one-liners while having access to a missile launcher seems promising. And I’m taking the under for the proposition of whether a
ripped Reacher sheds his shirt within three episodes. Also on Amazon Prime: Recommending Prisoner’s Daughter (December 5) is a bet on talent. This domestic
drama has a familiar outline, with an ageing and terminally ill criminal having his sentence commuted on the grounds that he lives with his estranged daughter,
a single mother and Las Vegas waitress struggling to make ends meet and connect her son with a positive role model.
</item 3>

<item 4>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The supporting cast includes Matt Day (Rake) and Jonathan LaPaglia (The Slap).

Advertisement

Also on Binge: I won’t spoil it, but there was a nerve-shredding cliffhanger in the first season of Vigil (December 11) that I still think about far too often.
That’s a pretty strong indicator that this Scottish crime thriller, where a police detective was assigned to a murder investigation on board an on-duty British
nuclear submarine, pushed the right buttons. The show’s second season stays on dry land but retains the military focus: when an attack drone demonstration at a
British army base goes tragically wrong, Detective Chief Inspector Amy Silva (Suranne Jones, Gentleman Jack) and her now pregnant partner, Detective Sergeant
Kirsten Longacre (Rose Leslie, Game of Thrones), are called in to investigate. Expect a fast pace and significant twists – this series doesn’t do quiet
contemplation.
</item 4>

<item 5>
After a Stunning Snub, College Football Is Facing an Identity Crisis (The New York Times, 2023-12-03T23:04:37+00:00)
It’s very easy to fathom why the committee couldn’t choose between Alabama and Texas. Alabama is a one-loss SEC champion that beat Georgia on Saturday, ending
the Bulldogs’ 29-game winning streak. Texas, a one-loss Big 12 champion, beat Alabama by 10 points in Tuscaloosa in September.

Many fans were hoping that the SEC would be left out entirely for the first time, but the committee — charged with picking the “best teams” — couldn’t ignore
what the ultra-talented Crimson Tide accomplished. But if Alabama goes, how could the committee leave the team out that beat it?

It couldn’t.

This is probably the path of least resistance. Outside of Florida State fans, the general population will move on convinced that the Playoff semifinals will be
more entertaining with more high-level teams. The best teams, as they say, won out.

The problem with choosing the best is that it’s entirely subjective and ultimately misleading given this is a sport that routinely features unpredictable
results and unforeseen runs.
</item 5>

<item 6>
College football odds, lines, schedule for Week 6: Texas, Alabama, Notre Dame among favorites in ranked games (CBSSports.com, 2023-10-01T22:41:50+00:00)
While there isn't a ton separating these teams statistically on either side of the ball, Notre Dame is the more battle tested of the two, so it's not a shock to
see the Irish checking in as a touchdown favorite. This is Louisville's first time facing ranked competition in 2023. It should give the best idea yet of what
Brohm's squad is truly made of.

No. 11 Alabama (-3.5) at Texas A&M: The Crimson Tide have seemingly started to find a groove after an uninspiring 2-1 start, beating Ole Miss and Mississippi
State a combined 64-27 for a 2-0 start in SEC play. But now comes a Texas A&M team that has caused fits for Alabama in their last two meetings. The Aggies
stunned the top-ranked Tide on a walk-off field goal when Alabama last visited Kyle Field in 2021.
</item 6>

<item 7>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
The high-school students of season one, Oly (Nathalie Morris) and Santi (Carlos Sanson Jr), who were thrown together when a hook-up turned into a teenage
pregnancy, are now a career woman and stay-at-home dad while their daughter, Jacinda (Ava Cannon), is in primary school. Bump tugs at the heartstrings, but with
hard-earned understanding and a feel for the contrary demands of family. Please keep it coming. Also on Stan: Revealed: Ben Roberts-Smith Truth on Trial
(December 10) is a feature-length documentary that provides the inside story to one of Australia’s most contentious and headline-making pieces of investigative
journalism: the five-year quest to unearth the truth behind rumours that the country’s most decorated living soldier, Ben Roberts-Smith, committed war crimes in
Afghanistan.
</item 7>

<item 8>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
Credit: Binge My top Binge recommendation is Strife (December 6). It’s not a direct adaptation, but this new Australian comic-drama about a woman trying to keep
up with her own life is based on Mia Freedman’s 2017 memoir, Work Strife Balance. Asher Keddie, who has previously summed up the conflicting demands on
professional women in Offspring and Paper Giants: The Birth of Cleo, plays the fictional Evelyn Jones, a blogger who strikes a chord and becomes an online
publisher and media commentator just as her marriage is coming apart. Evelyn keeps getting pulled in every direction, a situation that should be both comically
rich and smartly telling in the hands of the show’s creator, Sarah Scheller, who previously put together the terrific motherhood comedy The Letdown (currently
on Netflix). The supporting cast includes Matt Day (Rake) and Jonathan LaPaglia (The Slap).
</item 8>

<item 9>
The best shows to stream in December (The Sydney Morning Herald, 2023-11-30T22:00:00+00:00)
A two-part space opera – the sequel is scheduled for next April – that Snyder originally pitched as a Star Wars spin-off, it’s a Seven Samurai-influenced epic
about a former soldier, Kora (Atomic Blonde’s Sofia Boutella), who recruits a group of mercenaries (Charlie Hunnam, Djimon Hounsou) to defend the farmers on a
moon threatened by the galaxy’s authoritarian ruler. Digital science-fiction spectacle is a given, but can Snyder deliver genuine emotional stakes? November
highlights: David Fincher hit the mark with his assured hitman drama The Killer, documentary Last Stop Larrimah was a fascinating outback mystery, Robbie
Williams was a star telling his own story, but prestige drama All the Light We Cannot See fell short. Binge Opal (BeBe Bettencourt), Christine (Maria Angelico),
Jeeet (Olivia Junkeer), Penny (Bryony Skillington) and Evelyn (Asher Keddie) in Strife. Credit: Binge My top Binge recommendation is Strife (December 6).
</item 9>

<item 10>
Shayda director Noora Niasari on family violence, Iranian liberation and taking her first film to the Oscars (The Guardian, 2023-10-01T14:00:47+00:00)
When Noora Niasari was five years old, she lived in a women’s shelter with her Iranian mother. They were fleeing family violence in a country that wasn’t
entirely familiar, trying to make a new life.

That personal experience has informed Niasari’s debut feature, Shayda, which has been storming the global festival circuit since it premiered at Sundance film
festival in January, winning an audience award. Released in Australia on 5 October, the film has already claimed the top prize at CinefestOz, opened the
Melbourne international film festival, and been selected to represent Australia in the international film category at the Oscars.

It’s a sensational reception for a first film, particularly given the specificity of its story: Shayda is a dramatisation of Niasari’s early life, set in the
Iranian diaspora community of suburban Melbourne. “It was something I had experienced, but I hadn’t really seen on screen before,” Niasari says of the movie she
started thinking about straight after finishing film school.
</item 10>
=== END ITEM id=211fdd70c310145e ===
