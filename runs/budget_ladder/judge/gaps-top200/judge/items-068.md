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

This file has 1 items.

=== ITEM id=fa30a3881afc34d2 ===
Gold sentences and facts:
Sentence 0: The present Board of Trustees of the Fund which consists of the Secretary of Education as Chairman with the Director-General of the National Economic and Development Authority, the three Presidents of the Association of Christian Schools, Colleges and Universities (ACSCU), the Catholic Educational Association of the Philippines (CEAP) and the Philippine Association of Colleges and Universities (PACU) shall also constitute the proposed Board of Trustees of the PhilEd.
  Fact 0.0: The present Board of Trustees of the Fund consists of the Secretary of Education as Chairman.
  Fact 0.1: The present Board of Trustees of the Fund includes the Director-General of the National Economic and Development Authority.
  Fact 0.2: The present Board of Trustees of the Fund includes three Presidents of the Association of Christian Schools, Colleges and Universities (ACSCU), the Catholic Educational Association of the Philippines (CEAP), and the Philippine Association of Colleges and Universities (PACU).
  Fact 0.3: The present Board of Trustees of the Fund shall also constitute the proposed Board of Trustees of the PhilEd.
Sentence 1: In addition, Andrew Wilkinson, 72, has informed the HSF board of his intention to retire as a board director, which will reduce the company’s board to five directors.
  Fact 1.0: Andrew Wilkinson is 72 years old.
  Fact 1.1: Andrew Wilkinson has informed the HSF board of his intention to retire as a board director.
  Fact 1.2: Andrew Wilkinson's retirement will reduce the company's board to five directors.

Retrieved items:
<item 1>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
That raises doubts over the future of current sporting director John Murtough and chief executive Richard Arnold, although manager Erik ten Hag is believed to
be on a solid footing despite United’s poor start to the season.

Expect Sir Dave Brailsford, the mastermind behind Team GB’s cycling success at the London 2012 Olympics and director of sport for Ratcliffe’s company INEOS, to
have a prominent role in any reshuffle.

Ratcliffe also has ambitious plans to upgrade Old Trafford and turn it into a 90,000-seat stadium.

He wants the deal ratified in time for the January transfer window, however due to FFP concerns, there is no guarantees United will be able to spend big.

Despite the fact he turns 71 a day before the board meeting, it appears Ratcliffe’s plans centre around long-term stability and success rather than a short-term
turnaround in United’s fortunes.
</item 1>

<item 2>
SBF Trial: The latest updates from the FTX collapse’s courtroom drama (TechCrunch, 2023-10-06T17:22:02+00:00)
The full breakdown of his testimony on his relationship with FTX, stretching back to 2019, can be found right here.

We also got a look at the composition of the SBF trial’s jury, which ranges from a train conductor to a retired investment banker who attended Stanford
University. You can listen to a special joint episode of our podcasts Equity and Chain Reaction to get a better sense of the vibe between the jurors and the
rest of the court.

For a full rundown of our coverage of the SBF trial, check below:
</item 2>

<item 3>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Just like PDIC which is funded from the premiums paid by the banks, PhilEd will fund this program from the premiums by the educational plan companies. PhilEd
will be ideally suited to do this as it could swap the failed educational plans with school vouchers from its repository of school vouchers.

The third dream is based on the realization of Filipino school graduates that their learning must continue even as they leave their alma maters. For in this
modern age, the fount of personal knowledge must continuously be replenished. In healthcare, we have the Health Maintenance Organizations (HMOs) which
continuously monitor and minister to our health. We need Lifelong Learning Organizations (LLOs) to continuously monitor and minister to our learning. HMOs exist
in the Philippines. LLOs do not. In partnership with the international development agencies and the private sector, PhilEd will create this industry. The
international development agencies will provide the technical assistance grants that will create the developmental and regulatory framework for the industry
while the private sector will organize the LLOs.
</item 3>

<item 4>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
Altman also co-founded Worldcoin, a biometric and cryptocurrency project that’s been scanning people’s eyeballs with the goal of creating a vast digital
identity and financial network.

___

Associated Press business writers Haleluya Hadero in New York, Kelvin Chan in London and Michael Liedtke and David Hamilton in San Francisco contributed to this
report.
</item 4>

<item 5>
Inside the $US2.3b venue that will transform the concert industry (The Sydney Morning Herald, 2023-10-19T18:00:00+00:00)
Sphere, in contrast, more wholly and subtly envelops you. “They are both legacy projects made by artists who have the career and track record to be able to look
at these things objectively in a way that a younger performer perhaps wouldn’t because it takes an entire lifetime of experience to make those kinds of choices
and make it work,” Williams says. The two shows also share British music stage architecture firm Stufish whose work ranges from the Queen’s Platinum Jubilee,
tours for Beyoncé and Jay-Z, Michael Bublé, Elton John and Madonna as well as the ABBA Arena in London. Stufish partner Ric Lipson (along with artist Es Devlin
and producer Brian Eno) collaborated on the U2 project for Sphere. “With the ABBA Arena, it’s absolutely designed for that show, but you could also imagine that
building having another avatar show in there, or indeed a live performance where people would use the technology that’s in the building as an immersive
environment,” Lipson says.
</item 5>

<item 6>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Music is music, and genres shouldn’t be defined by color. In fact, this business really needs to change its definition of “pop” music. There seems to be real
confusion there; we should be calling any music that streams in volume, “pop” music.

Our philosophy is that great ideas transcend genre. We have experts in every “genre” but we all share, collaborate and respectfully challenge each other. In
fact, I don’t even like the word, “genre.” Let’s change it!

Be honest: When you first heard “Unholy” – from that well-known smooth soul singer Sam Smith – what was your reaction? Did you know it was a smash hit?

Sam drove this record, from its creation through the decision for it to be the first single.
</item 6>

<item 7>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
Christopher Brown, JP Morgan, on the HSF board statement today (December 19)

In addition, Brown expressed his surprise that HSF asked HSM to “opine on the valuation given [HSM’s] conflict of interest”.

His point: If HSM turned around and said, “yep, HSF’s valuation is 25% too high, better bring it down”, then it would produce a new valuation for HSF that may
allow Blackstone (or the Blackstone-controlled Hipgnosis Song Capital) to launch an acquisition bid for the HSF portfolio. (Or, at least, a part of that
portfolio.)

The likely price for this hypothetical Blackstone bid would be smaller than the failed $440 million ($418.5 million post-costs) bid that HSC (via HSM) made for
a chunk of the HSF portfolio earlier this year.
</item 7>

<item 8>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
I have come to believe that if you know the meaning of the word “epistemology,” you absolutely should not testify in your own defense

“So it’s your testimony that your supervisees told you to stop asking questions?” Sassoon asked. She could have been filing her nails, her tone was so level.
Had Bankman-Fried called anyone in to ask who spent $8 billion? “I wasn’t trying to build out blame for it,” he said. He was focused on solutions! Did he fire
anyone? Nope!

We also saw an Alameda balance sheet from June 13th, 2022, that included the money it was borrowing from FTX as “ftx borrows.” Bankman-Fried seemed pretty hazy
on this, too.

If you are wondering how Bankman-Fried’s parents reacted to this, I can’t tell you — they weren’t there. I couldn’t really blame them. I wouldn’t want to watch
my child be vivisected, either.
</item 8>

<item 9>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
(Example from UMG’s filing: “The wholesale appropriation of UMG’s enormous catalog of copyright-protected sound recordings and musical compositions to build
multibillion commercial enterprises [in AI] is anything but fair use.”)

As well as part-explaining Sony Music’s refusal to be included in ‘Dream Track’ thus far, Google’s USCO filing also perhaps explains the careful words selected
by Robert Kyncl and especially Sir Lucian Grainge in their respective comments endorsing YouTube’s AI experiment.

(Grainge’s statement, remember, began: “We have a fundamental responsibility to our artists to ensure the digital ecosystem evolves to protect them and their
work against unauthorized exploitation, including by generative AI platforms…”)

One interesting final observation on the clutch of artists who agreed, with their record companies, to enter the YouTube ‘Dream Track’ trial?

They’re stars, for sure.
</item 9>

<item 10>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
Looking at the global picture, beyond Spanish-speaking artists, there truly is something bigger at play here. We do see, all around the world, more and more
artists able to reach massive levels of success, not only in their own markets, but internationally too, without the need to for major label support and
traditional label deals.

At Believe, Inigo has of course been a fantastic example of this. But we have also had similar success stories in other markets, notably France, where the Top 5
albums of the week of June 16th where all by artists signed to Believe directly or through their labels.

“Looking at the global picture, beyond Spanish-speaking artists, there truly is something bigger at play here.”

Elsewhere in Europe, Blanco has been skyrocketing in the UK, while RAF Camora & HoodBlaq in Germany also peaked at #1 in June 2023 in the Official German Album
Charts for RAF Camora’s XV RR, a re-edition of his album XV.
</item 10>

<item 11>
Theatre producer and Everton chairman Kenwright dies (BBC News - Entertainment & Arts, 2023-10-24T16:32:09+00:00)
Chief executive Denise Barrett-Baxendale, chief finance and strategy officer Grant Ingles and non-executive director Graeme Sharp have all since left their
boardroom roles, but Kenwright remained in his post as chairman until his death.

In September, owner Moshiri agreed to sell his 94% stake to American investment fund 777 Partners.

The club said Kenwright had "worked hard" alongside Moshiri "right up until the day" of his liver operation to help facilitate the proposed takeover.

Moshiri said he was "deeply saddened" by the death of his "great friend".

"Bill was a force of nature and he certainly changed my life nearly 10 years ago when he first spoke to me about getting involved with the club he adored," said
Moshiri.

"He told me about this incredible club, a club that not only has history and heritage but was also a beating heart of our community and for that I will always
be grateful.

"He was a special soul, a man successful in so many different walks of life.
</item 11>

<item 12>
NMPA: Generative AI is ‘the greatest risk to the human creative class that has ever existed’ (Music Business Worldwide, 2023-11-30T21:28:50+00:00)
That argument could yet come into play in Anthropic’s legal battle with Universal.

And given the high stakes involved – for the music industry, for the tech industry and for the shape of culture going forward – that case, along with the US
Copyright Office’s study of AI and copyright, are worth keeping a close eye on.

JKBX (pronounced "Jukebox") unlocks shared value from things people love by offering consumers access to music as an asset class — it calls them Royalty Shares.
In short: JKBX makes it possible for you to invest in music the same way you invest in stocks and other securities.Music Business Worldwide
</item 12>

<item 13>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
No, we don’t find out who that friend is, nor do we find out if that particular investment was ever made — SBF did raise some $2 billion, including $1 billion
in 2021, from backers that included Sequoia, Temasek, Tiger Global and dozens more.

But we do find out that another investment, of sorts, was made on that day: Lewis himself was so taken with the idea of SBF and his apparent brilliance that he
came away with the decision to write about him.

“Eighteen months earlier, he had nothing. Now he had $22.5 billion. He was the richest person in the world under 30 [and] he was going to spend it to save
humanity from extinction,” he said. “My jaw was on the floor.”

The two proceeded to meet more than 100 times over the next two years. As SBF’s fame and his company’s bank account grew, 60 Minutes itself even got involved.
</item 13>

<item 14>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
They’re stars, for sure. But in both the case of Universal Music Group and Warner Music Group, they’re – currently anyway – not the biggest megastars on either
company’s books.

You might not expect, at this early stage, for the likes of UMG to put forward Drake, Taylor Swift, or The Beatles – or for WMG to put forward Ed Sheeran or Dua
Lipa – to be guinea pigs in any early AI music experiments, even if they’re run by ‘friends’ of the music industry like YouTube.

You might, then, also understandably wonder if there have been significant licensing payments made by YouTube to UMG and WMG for the right to play with the AI
vocals of artists who have signed off on ‘Dream Track’ thus far. And, if so, if these payments are being placed against any as-yet-unrecouped advances that some
of these artists may have on their label accounts.
</item 14>

<item 15>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Mid-pandemic, Vaughn entered CMG with bold ideas, but it didn’t take a genius to figure out there was a culture clash: Within a startlingly short 12 months,
Vaughn was gone from CMG. (He has since launched his label JV, Signal Records, with Sony‘s Columbia).

In the wake of this corporate untidiness, Jubelirer was (some may suggest was overdue-ly) named Chair & CEO of Capitol Music Group. Her most pressing brief?
Calm everything the hell down, and get the Good Ship Capitol out of the eye of the hurricane.

So, the mood at that Chinese dinner? Understandable.

Yet if some nervous energy was detected that night, so was a healthy confidence. Jubelirer and co. have been putting both to good use ever since.
</item 15>

<item 16>
‘AfroFuture’s vision is to bring African art, cuisine, fashion, and music to a global audience.’ (Music Business Worldwide, 2023-10-30T20:29:31+00:00)
As we continue to gain momentum and garner more popularity around our “Road to Afrofuture” events, we’ll aim to explore additional locations and expand our
reach to more diverse markets.

What is the AfroFuture Foundation?

The AfroFuture Foundation is a program we established to give back to the local Ghanaian community in a long-term and meaningful way. Through our philanthropy
efforts, we’re able to connect with local groups and international charities to educate and feed students and families in Accra. Our foundation goals are
strategically aligned with the United Nations’ 17 sustainable development goals.

In 2017, we had the opportunity to collaborate with local schools within Madina Zongo, Greater Accra, and Kumasi Ashanti Region, to provide $5,000 in school
supplies (notebooks, pads, pencils, pens, erasers, textbooks) and bookbags. This initiative was our initial commitment to the 4th sustainable development goal
of quality education.
</item 16>

<item 17>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
Altman posted Friday on X: “i loved my time at openai. it was transformative for me personally, and hopefully the world a little bit. most of all i loved
working with such talented people. will have more to say about what’s next later.”

The Associated Press and OpenAI have a licensing and technology agreement allowing OpenAI access to part of the AP’s text archives.

Altman helped start OpenAI as a nonprofit research laboratory in 2015. But it was ChatGPT’s explosion into public consciousness that thrust Altman into the
spotlight as a face of generative AI — technology that can produce novel imagery, passages of text and other media. On a world tour this year, he was mobbed by
a crowd of adoring fans at an event in London.

He’s sat with multiple heads of state to discuss AI’s potential and perils.
</item 17>

<item 18>
SBF Trial: The latest updates from the FTX collapse’s courtroom drama (TechCrunch, 2023-10-06T17:22:02+00:00)
Much of said funding came from customers, and Easton testified that he found that user deposits were used by both FTX and Alameda to purchase real estate, make
investments or direct funding toward political causes and charities.

SBF trial: What we learned in week two

The second week of the trial’s standout testimony came from Alameda Research’s former CEO Caroline Ellison, who claimed she took $14 billion from customers to
repay debts to lenders, using them as a line of credit under the instruction of SBF. Ellison also went into detail about how a $2 billion venture fund, FTX
Ventures, was funded by money that had previously been allocated to Alameda from third-party lenders.

And though there are no charges of bribery in the case, Ellison also testified to paying Chinese officials $150 million to restore access to $1 billion in
frozen trading accounts.

SBF trial: What we learned in the week one

As expected, the opening statements in the SBF trial were spicy.
</item 18>

<item 19>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
Social media and digital music services have now become the #1 source of music discovery. Believe has developed an innovative, AI and data-driven expertise to
develop tracks and artists that is unique in the music industry.

“The success of Si No Estás illustrates very well how much artist development has changed. Social media and digital music services have now become the #1 source
of music discovery.”

The key to success is great partnerships with the artist and his label, and being able to combine strong AI data-driven expertise to maximize momentum for an
artist and a track at the right time with the right tools and the right partnerships, supported by both local and global teams.

This last element is particularly important, and truly one of Believe’s strengths: being able to mobilize our teams multi-locally and globally to accompany
audience development for our artists. We expect this is only the beginning for Iñigo Quintero and also anticipate many more successes like his in the future.

How did it end up distributed by Believe via Acqustic?
</item 19>

<item 20>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
For this, the economy must grow its per capita income above the threshold set by the World Bank, which means a gross national income (GNI) per capita of at
least $4,466. In 2022, the Philippines achieved a GNI per capita of $3,950.

The second is to lower the poverty level from 18.1% in 2021 to single digits by 2028 — the end of the term of the current administration. Both indicators
require high growth rates. For the next year through 2028, the government pencils the growth rate between 6.5% and 8%.

Growth is expected to be investment-led with the implementation of structural changes such as the Corporate Recovery and Tax Incentives for Enterprises (CREATE)
law, which lowered the corporate income tax rate, and the amendments to the Public Service Act (PSA), Foreign Investment Act (FIA), and Retail Trade
Liberalization Act (RTLA), which further liberalized the economy. The new legislation is expected to attract more local and foreign investment, especially in
the liberalized sectors.
</item 20>

<item 21>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
In Fiscal Year 2022, this amounted to P74 billion.

Moreover, under the Universal Health Care Law, PhilHealth receives 50% of the government share from the income of the Philippine Amusement Gaming Corp. (PAGCOR)
as well as 40% of the Charity Fund of the Philippine Charity Sweepstakes Office (PCSO). In 2022, this amounted to P188 billion.

In like manner, in addition to the school vouchers funded under the Expanded Government Assistance to Students and Teachers in Private Education Act, we suggest
that PhilEd be allocated a share of the taxes imposed on our extractive industries. This is based on the argument that the depletion of our natural resources
can only be justified if the taxes collected will enhance our human resources.

Like PhilHealth, PhilEd could also be mandated to receive a percentage from the collection of documentary stamps which have recently been raised.

Finally, PhilEd can be given access to the Special Education Funds of the local school boards of the Local Government.
</item 21>

<item 22>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
This all seemed to hint at a desire to build a ‘Content ID’-style system on YouTube to control and police content made by cloning artists’ voices;

publicly committed to three principles/pledges behind its development of music-based . These pledges promised in said tools. They promised that, amongst other
things, would help YouTube . This all seemed to hint at a desire to build a on YouTube to control and police content made by cloning artists’ voices; Then,
earlier this month, YouTube announced it was developing a specific system for music partners that allowed them to request the removal of content on its platform
that “mimics an artist’s unique singing or rapping voice”.

Evidently, all of this was enough for Universal Music Group and Warner Music Group to dip their toe into the ‘Dream Track’ experiment – though not without
caution.
</item 22>

<item 23>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
Olea also discusses Believe’s unique position in the growth of Latin music – and, more generally, how she sees independent artists continually changing the game
in the global business…

What has been the story of Inigo’s global hit so far? Where did it come from and how did it explode in 2023?

Believe has been working with Iñigo Quintero since March of this year. The success of the track is the result of outstanding teamwork between the artist, his
label, Believe and our global digital partners, more specifically Spotify and TikTok in this case.

In the initial discovery phase, we developed the audience of the track with the label mostly through Believe’s expertise of marketing on Spotify. Secondly
thanks to our short-form video trends detection technology, we noticed some acceleration on the propagation of the track and consequently we leveraged our
partnership with TikTok, as well as coordinated promotion from all our teams around the world with Spotify.
</item 23>

<item 24>
Sony Music has issued nearly 10,000 deepfake takedowns… and other things we learned from Dennis Kooker’s speech about AI (Music Business Worldwide,
2023-11-30T21:28:03+00:00)
These products range from tools for “creative or marketing assistance”, to tools that “potentially give us the ability to better protect artist content or find
it when used in an unauthorized fashion” as well as “brand new products that have never been launched before”.

Kooker said that some of these conversations “also include potential equity investments which would accelerate the development of these companies”.

The Sony Music exec cited, as an example, a recent generative AI-powered project around a reissue and remix of an album. Although Kooker didn’t name it
specifically, SME did recently announce a generative AI project with The Orb and David Gilmour, which was a partnership between Sony Music Entertainment, Legacy
Recordings AI company Vermillio

“These artists are known for their cutting-edge experimentation in music,” said Kooker.
</item 24>

<item 25>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
In June 2022, he submitted a report to Bankman-Fried on Signal that showed $8 billion in customer money held in an internal database tracking the cash wired to
an Alameda account called "fiat at ftx.com" was missing. Yedidia said he and Bankman-Fried spoke about it at the pickleball court at the resort in Nassau,
Bahamas. He asked his boss if things were OK. He was concerned because it "seemed like a lot of money" from FTX customers was at risk. "Sam said, we were
bulletproof last year. We aren't bulletproof this year," Yedidia testified. Yedidia said he asked when they would be bulletproof again. Bankman-Fried said he
wasn't sure, but it may be six months to three years. Yedidia said Bankman-Fried appeared "worried or nervous," which he said was atypical.
</item 25>

<item 26>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
We were so fortunate to have the talent, and friendship, of [now-Virgin Music Group President] Jacqueline [Saturn] and her team as part of our company for many
years.

“We were so successful in building [Caroline/Virgin Music], that it really was only a matter of time before the other labels within UMG would want to grow a
similar business within their groups.”

We were so successful in building that end of the business, that it really was only a matter of time before the other labels within UMG would want to grow a
similar business within their groups. It wouldn’t have made sense to have multiple indie label/artist services divisions within UMG, so the plan to globalize
Virgin and scale it to work with all the labels made so much sense.

Do I miss having Jacqueline and her team only a few steps away? Of course.
</item 26>

<item 27>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
At the same time, we must help artists achieve their greatest creative and commercial potential…” Sir Lucian Grainge on UMG’s decision to license YouTube’s
‘Dream Track’ experiment

Robert Kyncl, CEO of Warner Music Group – and an ex-high flyer at YouTube – commented: “With each major leap in technology, the music industry navigates a fresh
set of challenges and opportunities.

“It’s not always the case that, from the outset, tech platforms partner with artists, songwriters, labels, and publishers to experiment, iterate, and find
possible solutions.

“YouTube is taking a collaborative approach with this Beta. These artists are being offered the choice to lean in, and we’re pleased to experiment and find out
what the creators come up with.”

Why, then, did Sony Music not join its rivals in granting YouTube and ‘Dream Track’ access to any of its active artists’ licensed voices?
</item 27>

<item 28>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
), the Oil Price Stabilization Fund, the Bangko Sentral ng Pilipinas, and the Central Bank-Board of Liquidators. It is allocated for the implementation of
various government programs and projects, the operation of government offices, payment of salaries of government employees, and payment of public debts. These
expenditures are classified by expense class, sector and implementing unit of government (dbm.gov.ph).

The sources of appropriations of the annual budget are: 1.) new general appropriations legislated by Congress for every budget year under the General
Appropriations Act (GAA); and 2.) existing appropriations previously authorized by Congress. Under the Constitution, Article VI, Section 29, no money can be
withdrawn from the Treasury except in pursuance of an appropriation made by law.

The DBM calls a budget balanced when revenues match expenditures or disbursements. When expenditures exceed revenues, the government incurs a deficit which may
result in the following situations: a.)
</item 28>

<item 29>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
But traditional politicians (called “trapo” in the Philippines) might have it in their hearts to think about the country and the welfare of future generations.

How many generations will pay for the monstrous debt incurred for the dubious objectives and vanities of some today?

Amelia H. C. Ylagan is a doctor of Business Administration from the University of the Philippines.

ahcylagan@yahoo.com
</item 29>

<item 30>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Portfolio Management Services (PMS)

PMS guidelines in India date back to 1993, but this investment avenue has grown in popularity with HNIs recently. The growing financialisation of savings, the
formalisation of the economy, and the growing prosperity of tier 2 and 3 cities have resulted in an increase in AUM (excluding EPFO/PF), which stood at ₹5.28
lakh crore as of July 2023. Because the minimum investment is ₹50 lakh, this option is also only available to HNIs. Both PMS and mutual funds provide expert
guidance in navigating volatile markets and seizing investment opportunities that help create wealth. Because mutual funds cater to retail investors, their
guidelines are relatively stringent, and compliance is rigorous.

Regarding PMS, the investment guidelines are somewhat more flexible, allowing portfolio managers to outperform mutual funds. Another feature that appeals to
HNIs is that the beneficial ownership of securities is that of the investors, as opposed to mutual funds, where the ownership is that of the fund.
</item 30>

<item 31>
Power struggle in one of Canada’s wealthiest clans has sister accusing chairman brother of ‘vendetta’ (Fortune, 2023-10-12T22:22:46+00:00)
Still Excluded

Both Rogers-Hixon and Martha Rogers said in documents that they’re still being excluded from some parts of board and committee meetings and are being given
redacted board documents.

“I cannot properly perform my duties as a director if information that is provided to the rest of the directors is being withheld from me,” Rogers-Hixon said in
her affidavit. The two sisters are seeking a judge’s order to force the company to share information with them and allow them to attend, in full, all meetings
of the board, as well as board committees they belong to.

Rogers took “reasonable steps” to protect company information from a competitor, Schmidt said. Rogers-Hixon and Martha Rogers could have resolved the matter by
choosing a different lawyer, “and they chose not to do so,” she added.

The court filing also suggests that Rogers-Hixon was forced out of her role as a director of Maple Leaf Sports & Entertainment, the company that owns Toronto’s
professional hockey and basketball teams and in which Rogers Communications is a large minority investor.
</item 31>

<item 32>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Do I miss having Jacqueline and her team only a few steps away? Of course. But I’m proud of the crucial roles they’ve played in Virgin’s growth and evolution,
and we work as closely together as we ever did.

On the flip side, Motown has returned as an imprint within CMG after a period as a standalone label. Obviously, that came with an inevitable downsizing process.
what shape is Motown in now and what does it add to the CMG makeup?

Motown is once again fully unified within CMG’s culture after being separate from the company for a couple of years. We have strengthened our longtime
partnership with Quality Control, with whom we continue to share tremendous success and plan for a big future.
</item 32>

<item 33>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
This plan gradually narrows the deficit to 3% of GDP by 2028, down from 7.3% in 2022, such that the debt-to-GDP ratio is reduced from nearly 61% in 2022 to a
more sustainable level of at most 53% by 2028.

DEBT MANAGEMENT

The National Government’s debt was less than 40% before the pandemic struck. It expended much of its fiscal space combatting the pandemic, incurring debt and
large budget deficits. While the current 61% debt-to-GDP ratio may be manageable for an emerging economy like the Philippines for some time, the country may not
have the fiscal space to respond to another potential domestic or external shock. If the debt continues to rise more than the economy, risks will increase, and
the government may “crowd out” private investment as it competes with the private sector for funds to service its debt.

The planned fiscal consolidation entails harmonizing the revenue needs with the promotion of investment through the structure and administration of the reformed
incentive system.
</item 33>

<item 34>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
The genie is not going back.”

But he cautioned that the technology to develop a Content ID-style system for is “not yet developed, but… people are working on that.”

{Believe CEO Denis Ladegallerie might disagree. In comments earlier this year, Ladegallerie said that the tools to recognize and flag AI-generated content are
just about ready to go, and he expects to see them implemented in the coming few quarters.)

2) The streaming audio business won’t experience the same problems currently hitting streaming video

The streaming video business is going through tough times.

Netflix experienced its first-ever decline in subscriptions last year (though it has since roared back to health); the subscriber count of Disney+ appears to be
in freefall; and talk is growing about ongoing consolidation of the many streaming video services that have come online over the past several years.

Asked if the audio streaming business is likely to go through something similar, Kyncl’s answer was unequivocal.

“No.
</item 34>

<item 35>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
So yeah, we are in that business.

“We are in the business of administering [rights], which means collecting revenue from thousands of platforms around the world; very complicated matters. But
we’re also in the business of ownership.”Music Business Worldwide
</item 35>

<item 36>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
Yet something conspicuous is not on there: any endorsement whatsoever from the world’s second-biggest recording company, Sony Music Entertainment, or its
artists.

Why is Sony missing?

MBW understands that Sony Music (the recorded music arm of Sony Music Group) has, like Universal and Warner, been in discussions for months with YouTube over
potentially licensing the ‘Dream Track’ experiment.

During this period of discussion, YouTube has made a number of positive announcements regarding the biggest issue for any rightsholder regarding AI-driven voice
replication of artists: their ability to police it.

In August, YouTube and Universal Music Group jointly announced that the video platform was launching an ‘AI Music Incubator’ – a program by which new tools and
innovations will be developed at YouTube in close conjunction with artists and the music biz.
</item 36>

<item 37>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
You had to right some turbulence…

Be careful what you wish for, right [laughs]?

As you well know, [before Jubelirer was named CEO/Chair] CMG had undergone a few leadership changes within a short period of time, and that turmoil was
compounded by the economic volatility of the pandemic. As a result, the company faced eroding market share, low morale, and a stagnant artist roster.

Because I had spent almost a decade here, I was uniquely situated to bring both a fresh perspective to the job and build a modern culture within the company,
while still honoring Capitol’s legacy in profound ways. Meaning, we could be a company that excels at launching and developing Ice Spice, and, at the same time,
bring real innovation and full-throttle commitment to the release of a new single from The Beatles. And everything in between!
</item 37>

<item 38>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
— Ryan Selkis 🪳 (@twobitidiot) October 2, 2023

Shameful that Michael Lewis is defending SBF. “They had a great real business. If no one had cast aspersions on the business, if there hadn’t been a run on
customers deposits, they’d still be making tons of money” – Michael Lewis That's not true. They are not a bank, they're… pic.twitter.com/vRKBbgzITe — Dan Held
(@danheld) October 2, 2023

But even so, Noff is defensive: She also believes crypto is no worse than the stock market, which can also be manipulated and mishandled.

“Even when you identify corruption, I don’t think that means we don’t believe in the system in question,” she added.

Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode.
</item 38>

<item 39>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
If a ‘superior proposal’ (versus the $440 million offer from HSC) is received during the ‘go-shop’ period, said HSF today – whether or not HSC uses its
‘matching right’ to beat it – it may be necessary to adjourn the HSF AGM (and therefore the 2023 ‘continuation vote’) into November.

In its note to shareholders today, the HSF board reiterated its belief – and Hipgnosis Song Management’s belief – that HSF owns “a unique portfolio of iconic,
culturally significant songs that will deliver strong long-term value as they benefit from the structural tailwinds in the music industry”.

The note added: “Furthermore, the [HSF] Board believes that the Investment Adviser’s approach to Song Management should enable the Company to outperform the
wider music market.
</item 39>

<item 40>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
It’s surreal when you see a new Beatles song, in 2023, as the cover of New Music Friday on Spotify, trending creations on short-form platforms, being played
across all current formats of radio, synced across network TV, and topping single charts. I’m really proud that Capitol was able to help present Now And Then to
the world, and that our team — led by Arjun — was integral to creating a global campaign worthy of the historic nature of this release. It’s certainly what The
Beatles deserved.

How great that It’s been such a global success, and that, once again, The Beatles managed to bring even a moment of unity to the world through the beauty and
power of their music. Being involved in this has been a real career highlight for me, without a doubt.
</item 40>

<item 41>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
For example, politics. Days after Clark was ousted, Petersen sent him a message — seen by CNBC — blasting one of his key female executives for wasting her days
at the company on "far left-wing political activism." The executive is a registered Republican. Stephens, the Founders Fund partner, also shared his contempt
for that executive weeks before Clark's departure, a person familiar with the board told CNBC. Stephens did not respond to CNBC's request for comment. Petersen
is also a venture partner at Founders Fund, the firm started by Peter Thiel, who was a prominent supporter of President Trump's 2016 campaign and more recently
bankrolled Senate candidates in Ohio and Arizona. Many of Thiel's closest confidantes at Founders Fund and elsewhere in the venture industry are outspoken
conservatives. Petersen's sole public political contribution in 2023 was to a Democratic political action committee associated with Sen. Joe Manchin of West
Virginia.
</item 41>

<item 42>
Sony Music has issued nearly 10,000 deepfake takedowns… and other things we learned from Dennis Kooker’s speech about AI (Music Business Worldwide,
2023-11-30T21:28:03+00:00)
Senior political figures in Washington are becoming increasingly interested in the impact of AI on the law.

On Wednesday (November 29), US Senate Majority Leader Chuck Schumer held an Artificial Intelligence (AI) Insight Forum to discuss the importance and role of
creative copyright and intellectual property in the development of AI.

Dennis Kooker, Sony Music Entertainment‘s President of Global Digital Business & US Sales, delivered a speech at the Forum, outlining the major music company’s
position on AI and copyright law.

Kooker’s public statements on the topic arrive a week after MBW pointed out that there was a notable lack of endorsement from SME, and its artists, of YouTube‘s
new experimental AI project called ‘Dream Track’ that lets creators clone the vocals of successful musicians.

The initial cohort of stars involved in the project, as we noted last week, include recording artists signed to Warner Music Group and Universal Music Group –
or labels within each of those two majors, but no Sony Music artists.
</item 42>

<item 43>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
MBW Reacts is a series of analytical commentaries from Music Business Worldwide written in response to major recent entertainment events or news stories. MBW
Reacts is supported by JKBX , a technology platform that offers consumers access to music royalties as an asset class.

In recent months, Warner Music Group CEO Robert Kyncl has been keeping a close eye on AI in the music industry – not surprising, given that he came to the music
biz from ‘Big Tech’, namely YouTube, where he was Chief Business Officer.

Nor is it surprising, given his current role, that he has been pushing for price hikes at music streaming services.

Both of these topics came up during Kyncl’s Q&A session at the Code Conference in Laguna Niguel, California, on Tuesday (September 26).
</item 43>

<item 44>
Twitch’s money guy talks about the revenue split controversy and its monetization long game (TechCrunch, 2023-10-26T22:28:10+00:00)
I have to wonder if those decisions to change these policies were in response to competition from other platforms.

I would say it this way: I think they are an acknowledgement, and maybe a closer connectivity to the community via Dan specifically. I credit Dan in his short
time as CEO to really make some big, hard decisions. Both the launch of Partner Plus, as well as simulcasting, the embed stuff we talked about in the keynote —
these are three things that I think are very much an acknowledgement of the feedback from the community. We’ve made that change, so I wouldn’t call it out of
competitive pressures. I would call it out of focus on the community.
</item 44>

<item 45>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Over the years, PEAC has evolved into co-implementing externally funded programs, namely the DepEd’s Education Service Contracting (ESC), Teachers’ Salary
Subsidy (TSS), the SHS Voucher Program (SHS VP), the In-Service Training (INSET), and the Bayanihan for Basic Education (BBE) as well as implementing internally
funded programs of assistance for private education in the areas of training, school quality assurance, school improvement programs, and grants programs.

In sum, the PEAC has been an effective instrument to operationalize “complementarity” between private and public schools as provided in the Philippine
Constitution. It has also been an incorruptible partner of the education agencies in efficiently co-implementing national subsidy programs for students and
teachers in private schools.

We propose that FAPE/PEAC structure and organization be moved to PhilEd. Operationally this would mean folding into PhilEd, the roles and responsibilities of
FAPE and PEAC as well as their financial resources.
</item 45>

<item 46>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
These annuities are regularly distributed by funds to the investors, giving them the characteristic of yield. When the fund reaches maturity, the assets may be
sold to another fund or infrastructure trust, resulting in capital gains in overall fund returns.

g) Venture debt funds: Start-up promoters frequently want to raise money without selling equity. As start-ups, they are unable to approach banks and mutual
funds. This is where venture debt funds, which specialise in providing credit to start-ups, come in handy. It goes without saying that such AIFs help these
start-ups raise funds at high rates. The higher returns of such funds and risk management appeal to risk-taking, yield-hungry investors.

The above fund list is not exhaustive but highlights some of the unique investment opportunities available to HNIs through AIFs. Many more such options are
available to investors, such as special situation funds, real estate yield funds, and so on.

Along with the investment opportunities presented by AIFs, some other alternatives available to HNIs are:

2.
</item 46>

<item 47>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Our focus continues to be on building a rich world for their superfans.

“To us, success is not just about momentary chart position; merch, product drops, and experiential moments are key to building and maintaining engagement of
superfans. Streaming is crucial, but for many artists, these areas are equally so.”

And then, of course, there’s been the return of those little-known mop-tops, The Beatles – whose CMG-issued ‘comeback’, Now And Then, released in November,
recently hit No.1 in multiple territories including the UK, Germany, and Austria.

Structurally, Jubelirer has had some fun and games to contend with at CMG in her first two years in charge.
</item 47>

<item 48>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Folding FAPE/PEAC into PhilEd would mean the transfer of the funds of FAPE amounting to P277 million as of May 31, 2022 as well as the assets and liabilities of
PEAC amounting to P567 million as of May 31, 2022.

The DepEd programs presently being managed by PEAC and lodged in the DepEd budget such as the Educational Service Contracting (ESC) of P9.3 billion in School
Year 2021-2022, the Senior High School Voucher Program of P20.3 billion in School Year 2021-2022, and the Teachers Salaries’ Subsidy of P793 million in School
Year 2021-2022 will now be lodged in PhilEd.
</item 48>

<item 49>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Furthermore, PMS is available in two options: discretionary and non-discretionary. In the former case, the portfolio managers make all decisions; in the latter
case, the investor makes all decisions.

3. Market-linked Debentures (MLD)

For HNIs looking to invest a part of their investible surplus in debt, MLDs can be a prudent option. MLDs are non-convertible debt instruments whose returns are
tied to a specific financial market benchmark, such as the Nifty 50, the BSE Sensex, or the 10-year G-Sec. The maturity periods of MLDs can vary from one year
to five years.

Though the minimum investment for MLDs is ₹1 lakh, making it easier even for small investors to invest in them, they are more popular with the HNIs owing to the
complex structure of these debentures. MLDs, unlike traditional fixed-income securities, do not provide periodic interest payments before maturity. Income
multipliers and principal protection are common features of equity-linked MLDs.
</item 49>

<item 50>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
It’s your call whether you want us to do this, but we are more than happy to and would consider it the very least of our duty to the country, and could open it
up immediately if you reply saying you want us to. If we don’t hear back from you, we are going to go ahead and do it tomorrow.

Bankman-Fried did indeed open withdrawals for Bahamian customers. The upshot of this testimony seemed to be that Bankman-Fried had a cozy, perhaps even
inappropriately cozy, relationship with the Bahamian government — which isn’t what he’s on trial for but probably doesn’t make him look any better to a jury.

Sassoon successfully established yesterday that Bankman-Fried has a long history of dishonesty. Today, through a set of questions about what Bankman-Fried did
and didn’t do, she established that the story he told on direct examination was absurd.
</item 50>

<item 51>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
With the new bedfellows came a new revenue stream. Though Falun Gong practitioners had been a reliable source of small donations in previous years, in 2020 the
group started to receive gifts and grants from big money conservative donors.

While The Epoch Times is not required to list its donors, it reported $8.4 million in revenue from contributions and grants in 2020 and 2021. Tax documents from
that period filed by scores of donors, accessed through ProPublica’s nonprofit explorer, show some of those funds came from conservative donors and foundations.

In 2021, The Epoch Times received $55,750 from the National Christian Charitable Foundation, which connects anonymous donors with Christian causes, and $31,000
from Donors Trust, a fund for conservative and libertarian donors. Smaller donations came from individuals — real estate agents, investors and surgeons among
them — and small family foundations, most of which support right-wing causes, including evangelical Christian groups, anti-vaccine groups and far-right media
organizations.
</item 51>

<item 52>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
Today (September 28), HSF informed its investors that “credible third parties are already engaged in this go-shop process” following its announcement on
September 14.

As we’ve previously reported, there are potential obstacles in the way of these third parties’ bids. These include the fact that HSM (on behalf of HSC) has a
‘matching right’, meaning that if HSC decides to match the higher bid of a rival, HSF has to sell the catalogs to it – rather than the rival.

In addition, any ‘superior’ offer would have to exceed the aggregate cash net proceeds that would ultimately reach HSF’s coffers should HSC’s $440 million offer
be executed. (Read more about this condition through here.)

Still, it’s a theoretical possibility that a non-Hipgnosis company swoops for the 29 catalogs from HSF, and gazumps HSC in the bidding process.
</item 52>

<item 53>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
Sir Lucian Grainge, Chairman and CEO of Universal Music Group, said of UMG’s decision to offer a limited license to ‘Dream Track’: “We have a fundamental
responsibility to our artists to ensure the digital ecosystem evolves to protect them and their work against unauthorized exploitation, including by generative
AI platforms.

“At the same time, we must help artists achieve their greatest creative and commercial potential – in part by providing them access to the kind of opportunities
and cutting-edge creative tools made possible by AI.”

“We have a fundamental responsibility to our artists to ensure the digital ecosystem evolves to protect them and their work against unauthorized exploitation,
including by generative AI platforms.
</item 53>

<item 54>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
We are in a world where music discovery and consumption are now primarily digital, and artists have now understood that. They look for partners who get it too
and whose expertise will allow them to leverage digital platforms to reach new and existing audiences wherever they are.

“Artists today are also much more conscious of their career trajectory and look for better deals, with more freedom, more transparency, and more options.”

This is especially the case in Spanish-speaking markets, where music fans are amongst the most engaged audiences in the world, whether on digital platforms or
on social media. Music content is consumed with more frequency, in different formats, across multiple platforms and through different aspects related to the
track.

Beyond that, artists today are also much more conscious of their career trajectory and look for better deals, with more freedom, more transparency, and more
options. They want to keep ownership of their masters, and get better economics.
</item 54>

<item 55>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
“[It] is up to the [Hipgnosis Songs Fund] Board to satisfy itself that the independent valuer, whom it hires, is up to the job, rather than try and pin the
blame on [Hipgnosis Songs Management].” Christopher Brown, JP Morgan

Concluded Brown: “[It] is up to the [Hipgnosis Songs Fund] Board to satisfy itself that the independent valuer, whom it hires, is up to the job, rather than try
and pin the blame on [Hipgnosis Songs Management].

“Our view is that a breakdown in the relationship between Board and manager would not be optimal for maximising shareholder value.”

Brown further noted that JP Morgan would “not be surprised to see Citrin Cooperman resign, having been very publicly undermined by the [HSF] Board today”.

JP Morgan retained its ‘overweight’ rating against HSF’s share price “in spite of yet another [HSF] own goal”.
</item 55>

<item 56>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
The company said its board consists of OpenAI’s chief scientist, Ilya Sutskever, and three non-employees: Quora CEO Adam D’Angelo, tech entrepreneur Tasha
McCauley, and Helen Toner of the Georgetown Center for Security and Emerging Technology.

OpenAI’s key business partner, Microsoft, which has invested billions of dollars into the startup and helped provide the computing power to run its AI systems,
said that the transition won’t affect its relationship.

“We have a long-term partnership with OpenAI and Microsoft remains committed to Mira and their team as we bring this next era of AI to our customers,” said an
emailed Microsoft statement.

While not trained as an AI engineer, Altman, now 38, has been seen as a Silicon Valley wunderkind since his early 20s. He was recruited in 2014 to take lead of
the startup incubator YCombinator.
</item 56>

<item 57>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
Hollenbeck is a seasoned executive: after Intel (INTC), she spent time at Oracle (ORCL) and is on the board of Neythri Futures Fund, which invests in female
founders tapping into a growing base of South Asian female leaders. Although she’s been in tech for nearly 30 years, it hasn’t gotten easier to be a woman in a
male-dominated industry.

At most tech events, "there's never a line [outside] of the lady's room,” Hollenbeck said. “I think it's gotten materially better, but it's only gotten
materially better because we started from such a low point.”

Hollenbeck is proud that four of the top executives at Check Point (CHKP) are women and three women are on the board.

“That’s pretty amazing,” she said, pointing to data that shows the more women in leadership roles, the better they perform.
</item 57>

<item 58>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
That doesn’t sound a lot like the “mission” the board wants to advance. Then again, this shift didn’t happen today, and it certainly doesn’t seem like a
plausible reason for abruptly firing the CEO and a few others on a beautiful fall Friday afternoon.

6. What about IP and legal liability?

Altman told me at OpenAI’s Dev Day earlier this month that the company doesn’t want to incur any copyright problems by using (as I had asked about) datasets of
pirated books. But a lot of research I’ve been reading contradicts that, as does pretty much every AI data scientist I talk to. It’s exceedingly hard to imagine
that OpenAI built GPT-3 with the copyrighted books database (as seems to be the case) but not GPT-4 or succeeding models. (I was going to write this up next
week, so thanks OpenAI board for eating my lunch.)
</item 58>

<item 59>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Or what if, and again this is purely speculation, Altman has been secretly pursuing an internal project, perhaps at significant cost, against the advice of the
board and without the necessary safety measures that probably should accompany such research? It sounds a little wild, but firing your CEO like this is also a
little wild.

Some kind of major mismatch in the financial department could be cause for dismissal, but it’s hard to imagine what Altman could have kept from the board and
CTO that would be so damning.

There’s also the possibility that Altman was making personal investments in a way that the board disagreed with. With OpenAI poised to be a kingmaker in the
field, he would certainly be in a position of power. One would think that, as an ideologically driven person already rich beyond belief and at the head of the
world’s leading AI company, Altman would have risen beyond having to do this kind of side deal, or at the very least that scrutiny on him and those close to him
would prevent them. But one can never be sure.

4.
</item 59>

<item 60>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Prioritization. I think companies often use that word to mean, “we’re going to focus on one group of artists and ignore all the others.” For CMG, it means
defining what success can uniquely mean for each artist, and then delivering for them.

We identify which artists will benefit from, say, the close attention of a small group of people who will bring passion and nuance to marketing and development.
Others will clearly need the full power of our organization firing on all cylinders from the get-go.

What’s particularly changed in how you approach artist campaigns both domestically and internationally?

We engage directly with international partners earlier than ever before, and don’t unfairly rely on our ex-US affiliates within UMG to do the heavy lifting
early on. They have their own local repertoire to work on.
</item 60>

<item 61>
Flipboard becomes a federated app with support for ActivityPub (TechCrunch, 2023-12-18T16:00:49+00:00)
“What are the implications of federation in the front end? How do we think about curation and all the things, all the capabilities and tools that we’ve created
over the years? How does that work in a world that’s federated, and from a user experience point of view? That is a great question,” he said.

Despite all the changes, Flipboard is not in need of raising funds to support its new developments. It’s running off the profits of its own business as it moves
in this direction.

The company is also betting on the fact that federated social media may only be the beginning of what’s to come for the web overall.

“I saw what was happening with ActivityPub and it became very clear to me that this is the future of the web, period,” McCue said. “The social web is people
linking to pages and people linking to people. So it’s a much more intricate web.”

He sees Flipboard as a part of that opportunity.
</item 61>

<item 62>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
On Equity this week, the crew talked about the SBF trial; deals from VR firms Rainforest, At One Ventures, Section 32 and Greylock, where venture funding has
declined; and how Fearless Fund, a firm founded to invest in women of color, is being barred from awarding grants to Black women founders.

Meanwhile, Found featured Esther Rodriguez-Villegas from Acurable, a medical device company that makes patient-friendly wearable devices to diagnose and manage
respiratory conditions at home. As a career-long academic, Rodriguez-Villegas talks about how she never intended to be a founder until she learned about how the
currently available medical devices make it extremely difficult to detect and treat diseases like sleep apnea and epilepsy.

And over on Chain Reaction, Jacquelyn did a crossover episode with Alex about the SBF trial.
</item 62>

<item 63>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
The $440 million price also reflects a +51% premium on the value of the 29 catalogs implied by Hipgnosis Songs Fund’s public market cap for the 30 days ending
September 13.

What happened today?

Amongst the news confirmed by HSF today (September 28) is that the firm’s Chair of its board since 2018, Andrew Sutch, 73, is stepping down, both as HSF board
Chair and as a director of the company.

HSF says it’s begun a process to recruit a new Chair; Sutch (pictured inset) will leave his post as and when this person is hired, or in any case before HSF’s
AGM next year (in Q4 2024).

In addition, Andrew Wilkinson, 72, has informed the HSF board of his intention to retire as a board director, which will reduce the company’s board to five
directors.
</item 63>

<item 64>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
It’s important to consider the past track record and management team before making investment decisions. Consultation with investment advisors who are
knowledgeable in this area can undoubtedly be beneficial.

The author is President & Head, Nuvama Wealth
</item 64>

<item 65>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
YouTube says it paid out over USD $6 billion to music rightsholders in the year to end of June 2022, with around $2 billion of that coming just from ads on
user-generated content.)

However, the October US Copyright Office filing from Google has definitely put the cat amongst the pigeons at Sony Music HQ. As we’re sure it has at the other
two major record companies.

“Any prohibition or limitation on the use of copyrighted materials for purposes of Al training would undermine the purpose of copyright and foreclose the many
opportunities that come with this technology.” Google filing with the US Copyright Office, October 30

Witness Universal Music Group’s own filing with the US Copyright Office on the topic of AI. It couldn’t offer a starker contrast to Google’s assertion that
“prohibition or limitation on the use of copyrighted materials for purposes of Al training would undermine the purpose of copyright and foreclose the many
opportunities that come with this technology”.
</item 65>

<item 66>
Sony Music has issued nearly 10,000 deepfake takedowns… and other things we learned from Dennis Kooker’s speech about AI (Music Business Worldwide,
2023-11-30T21:28:03+00:00)
“About the time that we started the discussion with this artist, we had begun informal talks with a generative AI start-up company whose business model focused
on working with IP rightsholders the ‘right way’.

“In other words, they respect intellectual property rights and want to work with rights holders in ways that enhance and protect the copyrighted works.”

3. SME has asked Congress to embrace a set of principles around generative AI

Kooker told the lawmakers during his speech on Wednesday that “if copyrights are protected and enforced appropriately, we are at the beginning of a multi-decade
marathon that will change the creative and commercial landscape for music”.

With that in mind, Kooker explained that Sony Music has established a set of principles to guide the company’s decision-making around generative AI.

“If copyrights are protected and enforced appropriately, we are at the beginning of a multi-decade marathon that will change the creative and commercial
landscape for music.”
</item 66>

<item 67>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Let us look at a few examples of such investment opportunities:

1. Alternative Investment Funds (AIFs)

These funds were launched in 2012 after the market regulator SEBI issued guidelines for their management. The guidelines enable AIFs to identify and make
investment opportunities available to investors in the public and private markets. AIFs, for example, can invest in listed and unlisted equities via private
equity, infrastructure assets, venture debt, stressed assets, start-ups, and so on.

As a result, the term “alternatives” came about. The guidelines have divided these funds into three categories to make it easier for investors to understand the
fund’s investment objective. These categories are I, II, and III.

A noteworthy feature of AIFs is that their returns are generally uncorrelated with publicly traded equity or debt markets, providing a natural hedge against
volatility and genuine portfolio diversification.

Because of the minimum investment threshold of ₹1 crore, AIFs are only available to HNIs.
</item 67>

<item 68>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
At that time, he said, many predicted ad agencies were headed for the scrap-heap thanks to the arrival of Google’s AdWords, which allowed any business to set up
a customized ad campaign on Google services.

Yet ad agencies didn’t go extinct. Today, “they’re the largest customers of companies like Google,” Kyncl told the audience at the Code Conference.

“In the year 2000, when AdWords came out, everybody was predicting their deaths because all the brands [could] just go direct to AdWords and buy ads… However,
what happened was lots of different platforms emerged. Lots of ad tech emerged, complexity increased exponentially, and brands needed help with that, and the
agencies provided that value.

“And I see a very close analogy [between that and] our business. Music is incredibly broadly distributed. Everybody on earth listens to music. We’re on every
platform. And the complexity is high.
</item 68>

<item 69>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Here, MBW gets into it with Jubelirer regarding her first two years in charge at CMG – and, particularly, how she’s overcome the challenge of quelling, and then
re-energizing, one of the most iconic label brands in existence…

Capitol Music Group is in significantly stronger shape than it’s been for a while. It also feels meaningfully influential in pop culture – with several tracks
in TikTok’s end-of-year / most popular playlists. It’s fair to say things looked less steady when you took over as CEO & Chair in 2021. You had to right some
turbulence…

Be careful what you wish for, right [laughs]?
</item 69>

<item 70>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
“No. Music is much more resilient. So first, I think what happened in the last 15 years is incredible. They had literally zero people in the subscription model
and now we have 700 million people in the world in the premium experience… which is incredible.

“And I think really credit goes to Daniel Ek for forging the path for everybody. And then companies like Apple and YouTube and Amazon following and building up
the [music] business. It’s pretty incredible what has happened.”

“You have to embrace technology, because it’s not like you can put technology in a bottle. The genie is not going back.” Robert Kyncl, Warner Music Group

Kyncl added: “I think the opportunity ahead of us is twofold. One, the continued growth in emerging markets, and also the GDPs of those countries will be rising
at the same time. So there’s lots of growth there.
</item 70>

<item 71>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Likewise the role of PhilEd would be to fund the education dreams of all Filipinos especially the neediest and most deserving.

Filipinos have three dreams in education. The first is to enroll in a chosen course in the school of their choice. This dream will be funded by the School
Vouchers Program which will now be transferred from DepEd to PhilEd.

The second dream, especially for Filipino parents, is to save enough money to fund the college education of their children, hence the prevalence of pre-need
Educational Plans. Unfortunately, most of the pre-need companies went into bankruptcies causing financial ruin and emotional distress to their plan holders.
There has been a massive market failure and so government must intervene. But intervention should not involve the government offering educational plans but
rather in insuring these plans. Just as the Philippine Deposit Insurance Corp. (PDIC) insures the bank deposits of Filipinos, so will the PhilEd insure their
educational plans.
</item 71>

<item 72>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
One of Jubelirer’s most successful gambits, indie distribution/services company Caroline (later Virgin Music) was in recent years ‘spun out’ of CMG – forming a
foundation for the global UMG priority venture that is today known as Virgin Music Group.

Meanwhile, Motown was also ‘spun out’ of CMG, to become a standalone frontline label, in early 2021… before being ‘spun back’ into CMG at the top of this year.
</item 72>

<item 73>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
Immediately after acquiring Psagot’s business (which mainly consisted of management of mutual funds and customer portfolios) Zim told "Globes": "Our headline at
Psagot is to restore its former glory. We haven’t come to make a killing in one or two years, and I don’t want to start selling the business on to other
entities… we’ll invest in the people, in the activity, in the organization, in the market, and we’ll form collaborations with many entities in the economy. We
want to bring new activities and a different aroma to the market."

But, as reported six months ago, Zim has started to look for someone to buy his entire stake in the investment house, or at least part of it. One of the names
mentioned in the press is that of Group Psagot CEO Yaniv Bender, who currently holds 7.4% of the company, as someone who could participate in such an
acquisition.
</item 73>

<item 74>
NMPA: Generative AI is ‘the greatest risk to the human creative class that has ever existed’ (Music Business Worldwide, 2023-11-30T21:28:50+00:00)
The NMPA made it clear it’s on the side of “opt in.”

“US copyright law is an opt-in system,” the NMPA said. “Opt-out regimes fundamentally undermine copyright protections by shifting the burden to obtain a license
away from users.”

The submission continued: “An opt-out scheme that requires rights holders to opt out on an AI company-by-AI company or application-by-application basis would
not be feasible, given the sheer volume of AI companies and applications; it is nearly a full-time job to keep up with developments in the AI marketplace…
Copyright owners, particularly individual creators and small businesses could not possibly meet such a burden.

“NMPA strongly opposes consideration of such a measure.”

“Opt-out regimes fundamentally undermine copyright protections by shifting the burden to obtain a license away from users.” NMPA

On this issue, the NMPA is fully aligned with UMG, which made a similar argument in its own submission to the Copyright Office.
</item 74>

<item 75>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
He said OpenAI still has a “deep bench of technical leaders” but its next executives will have to steer it through the challenges of scaling the business and
meeting the expectations of regulators and society.

Forrester analyst Rowan Curran speculated that Altman’s departure, “while sudden,” did not likely reflect deeper business problems.

“This seems to be a case of an executive transition that was about issues with the individual in question, and not with the underlying technology or business,”
Curran said.

Altman has a number of possible next steps. Even while running OpenAI, he placed large bets on several other ambitious projects.

Among them are Helion Energy, for developing fusion reactors that could produce prodigious amounts of energy from the hydrogen in seawater, and Retro
Biosciences, which aims to add 10 years to the human lifespan using biotechnology.
</item 75>

<item 76>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
And everything in between!

“CMG had undergone a few leadership changes within a short period of time, and that turmoil was compounded by the economic volatility of the pandemic. As a
result, the company faced eroding market share, low morale, and a stagnant artist roster. Because I had spent almost a decade here, I was uniquely situated to
bring both a fresh perspective to the job and build a modern culture within the company.”

Major kudos go to [President of Capitol Music Group] Arjun [Pulijal], my partner in all of this, who is a brilliant creative marketer and equally adept at
strategizing innovative paths for artists that range from Ice Spice and Offset to Troye Sivan and Paul McCartney. He’s a great motivator and I’m proud of how
he’s stepped into this leadership role and excelled over the past two years.
</item 76>

<item 77>
Check Point sees 'fantastic' year ahead even as rival report disappointing billings (Seeking Alpha, 2023-11-18T13:56:00+00:00)
"We have the right level of redundancies and business continuity plans in place around the world," Hollenbeck said. "So we're okay."
</item 77>

<item 78>
Sam Altman ousted as OpenAI’s CEO (TechCrunch, 2023-11-17T20:41:13+00:00)
Couldn't be a prouder brother. — Jack Altman (@jaltma) November 17, 2023

It’s unclear what missteps Altman might’ve made helming OpenAI… at present. But they evidently relate to his relationship with OpenAI’s rather unusual board
makeup and corporate governance structure — and perhaps OpenAI’s active talks to raise substantial new capital.

As a recent piece in VentureBeat explored, OpenAI’s for-profit subsidiary, OpenAI Global, LLC, is fully controlled by OpenAI’s nonprofit. While the for-profit
subsidiary is permitted to commercialize its tech, it’s subject to the nonprofit’s mission: attaining artificial general intelligence (AGI), or AI that can — as
OpenAI defines it — “outperform humans at most economically valuable work.”

The nonprofit OpenAI’s board has the power to both determine when the company has achieved AGI and exclude this AGI from IP licenses and other commercial terms,
including with Microsoft, one of OpenAI’s biggest investors and a steadfast integrator of OpenAI’s various technologies.
</item 78>

<item 79>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Stay tuned.

It’s kind of weird how The Beatles Now And Then has somehow slipped into the band’s canon – while enjoying modern chart success at the same time. How involved
were you in that project and what was your experience of it?

Never in a million years would I have thought I’d be involved in releasing a brand-new single from The Beatles. Arjun and I got a preview of the song from Jeff
Jones at Apple Corp earlier this year, and began planning and strategizing on a global level with him, along with UMG UK and [Universal Music Enterprises
President and CEO] Bruce Resnikoff and his team.

The whole experience has been a “pinch me” moment. The Beatles mean the world to me — I’m a massive lifelong fan and they are such an important part of our
company’s DNA.
</item 79>

<item 80>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Two years ago, this writer sat down for a Chinese meal on a chilly winter’s night in London with Michelle Jubelirer and some of her closest allies at Capitol
Music Group.

Jubelirer had just been promoted to Chair and CEO of the Los Angeles-based label group – a key pillar of Universal Music Group. The mood that night was suitably
celebratory… but it was also, it’s fair to say, imbued with knowledge of a tough road ahead.

Jubelirer was widely tipped as the natural successor to Steve Barnett when the British exec stood down as head of CMG in 2020.
</item 80>

<item 81>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
A Final thought…

As mentioned in the opening sentence of this article, there is plenty of drama surrounding HSF right now – from the ‘discontinuation vote’ we saw at the company
in October, through to a recent lawsuit launched against Hipgnosis Songs Fund by a former business partner of Merck Mercuriadis.

Yet, amongst all of the noise, what will likely most interest HSF’s investors (including the likes of Investec Wealth & Investment, Aviva Investors, and
BlackRock) is the ongoing underlying commercial performance of the firm’s copyrights.

How are Hipgnosis Songs Fund’s assets performing vs. the market? How is the company’s ‘premium-only’ acquisition strategy holding up against its promise of
growth “uncorrelated” to other industries? And what does all of this suggest about the ongoing growth potential of the HSF portfolio vs. the multiples that
Merck Mercuriadis paid to acquire it?
</item 81>

<item 82>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
its share price).

For example: On September 14, HSF’s market cap stood at approximately GBP £1.125 billion, which represented a 40% discount on the firm’s operative NAV of USD
$2.316 billion as of the end of March this year.

(Said ‘operative NAV’ was calculated by an independent valuer – Citrin Cooperman – using a discount rate of 8.5%.)

This is where the importance of that potential $440 million transaction comes in.

As MBW reported earlier this month, Hipgnosis Songs Fund’s shareholders are currently considering a proposal to sell 29 of the company’s catalogs to another
Hipgnosis company – the Blackstone-backed Hipgnosis Songs Capital (HSC) – for USD $440 million.
</item 82>

<item 83>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
This was a move mainly influenced by the fact Raine had managed to broker a deal with Todd Boehly to commit to invest £4.5bn to take control of Chelsea, giving
the Glazers grand ideas they could rake in as much as DOUBLE for a global sporting institution like United.

After several rounds of bidding, it quickly became clear the race for United was a straight shootout between Oldham-born Ratcliffe, who had previously offered
£4bn to buy Chelsea, and Qatari Sheikh Jassim bin Al Thani, who also professed to being a lifelong Red Devils fan and set up the ’92 Foundation’ in tribute to
the famous class of ’92 of David Beckham and company.
</item 83>

<item 84>
From Ten Hag’s future to a leaking roof: Ratcliffe’s Manchester United in-tray (The Guardian, 2023-12-25T10:00:20+00:00)
All three players left Nice this summer. Newcastle’s sporting director, Dan Ashworth, and Paul Mitchell, Monaco’s sporting director until March, are among those
mentioned in dispatches as a potential Murtough replacement.

Can any CEO make United a best-in-class elite club again?

Blanc, who has an MBA from Harvard, is billed as the “Lionel Messi of business” by Nice’s chief executive, Fabrice Bocquet. At 60 years old Blanc has been the
Juventus CEO and president, CEO at Paris Saint‑Germain and French Tennis, and the executive overseeing the Tour de France. But once he or whoever becomes
Arnold’s successor is in place, it will dawn rapidly that United are a one-off hydra-headed beast of a club which is treacherously difficult to control. And
there is this, too: across town Manchester City have accrued six championships since United’s last in 2013 and boast a commercial operation that leaves
Ratcliffe’s new concern light years behind.
</item 84>

<item 85>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Being involved in this has been a real career highlight for me, without a doubt.

If I could give you our patented MBW magic wand to change something about today’s business right here and now, what would it be and why?

We could be talking for hours about this, Tim, and there are a few things out there I’d like to change with that wand! But I’ll spare you an exhaustive rant and
focus on one issue.

We need more diversity at all levels and within all facets of the music industry, particularly on the label side.

“along with doing what I can to increase the number of women at our company. There just aren’t enough of us, particularly within the most senior ranks at the
labels.”

Diversity is a superpower.
</item 85>

<item 86>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Yet Lewis’s picture is a little less stark from the looks of the 60 Minutes episode. In fact, I’d say it’s not that clear at all if SBF is getting a kicking or
a coat of polish in this interview when you consider Lewis’s celebration of SBF’s self-proclaimed (yet not quite proven) idealism, and the “Bankman-Fried-shaped
hold in the world” that exists.

You could say that confused message is very apt for cryptocurrency, where the process by which it works is forever murky and often misrepresented, at least to
most people.

If SBF didn’t intentionally aim to cynically defraud a bunch of people, in the long run he became one of the many who disastrously failed to manage the risk
inherent in crypto speculation. That’s ultimately what happened with FTX, as financial discrepancies racked up between the exchange and its sister company
Alameda Research (a trader itself on the platform).
</item 86>

<item 87>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Could Altman have been working with — or against — OpenAI’s patron in secret? If Altman wanted to kill the golden goose by going independent, that might have
activated the board’s fiduciary or otherwise statutory duty. On the other hand, if he was negotiating some other deal, like an acquisition or deeper and more
exclusive integration, it could also have caused the board to bristle, either at the idea itself or at being excluded.

But if Microsoft was as shocked as the rest of us, as one report has it, it could hardly be the kind of high-stakes conspiracy some seem to be hoping for. But
one must assume that Microsoft would say that either way. Even if they’d been working with Altman on some kind of secret plan, they can truthfully say they were
surprised by his firing. (And they “remain committed to our partnership.”)

2. Do they disagree on long-term strategy?
</item 87>

<item 88>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Public policies attempt to fulfill one or more of the following objectives: efficiency, equity, and stability. Efficiency and stability are necessary conditions
for sustainable growth while equity helps make development inclusive.

This is the second article in our series following the 2nd SGV Tax Symposium, which focused on how a sustainable and effective tax ecosystem can advance the
sustainability agenda for both the public and private sectors.

In this article, we will discuss the Philippine strategy for sustainable development.

GROWTH THROUGH TRADE AND INVESTMENT

The Philippine Development Plan (PDP) 2023-2028 aims for a deep economic and social transformation to reinvigorate job creation and accelerate poverty reduction
by steering the economy back to a high-growth path. In this regard, two main performance indicators are identified and will be monitored by the National
Government.

The first is for the country to graduate into upper middle-income class status within the term of the current administration.
</item 88>

<item 89>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
Robert Kyncl, Warner Music Group

In Kyncl’s view, the solutions put in place to address UGC form a “blueprint” than can be used to address AI-generated content on platforms as well.

“When YouTube was formed… people started to upload content, including copyrighted material, which, obviously, put YouTube into hot water with lots of different
copyright holders. And I had the privilege of working through a lot of that and fix it up.

“But we made we made a very important decision, which was to go above and beyond the law, and build a fingerprinting software that allowed us to track the
copyright on our platform, and then have commercial relationship[s] with copyright holders to send them the money. Out of that we built a multi-billion-dollar
business, which now is a multi-billion-dollar business per year. And it was an incredible new revenue stream for everyone. AI is that with new super tools.”
</item 89>

<item 90>
Legacy vs ego: The Springboks are playing for South Africa, the All Blacks are playing for themselves (The Roar | Sports Writers Blog,
2023-10-26T22:19:21+00:00)
“We don’t want to talk too much about post-game stuff, but that was a tough one, probably the toughest I have had as a coach. He took it the way I expected him
to. He’s a champion.”

Papali’i said the All Blacks were intent on sending their leaders out on a high.

“There’s a few leaders in the team, it’s going to be their last game in the jersey, so it’s a big game for us and even the other players that are staying,
knowing that we want to send those boys out on a high,” he said.

“How much they put into the jersey. We are standing on their…what’s that quote? It’s standing on the shoulders of giants.”

The generational change isn’t just occurring on the field but off it, too.

Advertisement

Foster will depart the All Blacks set up after 12 years, the last four as head coach.
</item 90>

<item 91>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
That price, according to HSF’s board, represented a 14.2% discount on Citrin Cooperman’s valuation of this portfolio as of September 30 (something we’ll come
back to).

As part of its announcement this morning, the HSF board took something of a swipe at its investment adviser, Merck Mercuriadis‘ Hipgnosis Song Management.

After seeing Citrin Cooperman’s latest valuation and believing it to be too high, said HSF, it then “sought advice from Hipgnosis Song Management… which is
majority owned by funds managed and/or advised by Blackstone, on their opinion on the independent valuer’s valuation.”

HSF’s board added: “Hipgnosis Song Management… eventually provided an opinion, which was heavily caveated, such that the Board has concerns as to the valuation
of the Company’s assets in its interim results.”
</item 91>

<item 92>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
It’s now all about building upon that success and accompanying the artist and the labels we service in their next phase of growth. This is made possible thanks
to Believe’s unique ability to adapt the level of service to the needs of the artist and label: the more successful they become, the more their needs evolve,
and the more we are able to provide the best support to supercharge that growth.

I know Inigo is Spanish, but what would you say is driving the ability of Latin artists (particularly Latin American artists) to date to have global hits on
distribution agreements – without signing (even licensing) deals with major record labels?

Spanish-speaking music, from Spain and Latin America, just keeps getting bigger. Spanish and Latin artists have much more options to develop their audiences and
monetize their music at each stage of their career.

Artists like Iñigo Quintero and labels like Acqustic are prime examples of this profound shift within the Latin and wider music industry.
</item 92>

<item 93>
‘AfroFuture’s vision is to bring African art, cuisine, fashion, and music to a global audience.’ (Music Business Worldwide, 2023-10-30T20:29:31+00:00)
This initiative was our initial commitment to the 4th sustainable development goal of quality education. The following year, we partnered with the Water Aid
Foundation and raised 10,500 Ghana Cedis (over $2,000) to provide clean water to families in need in the Northern Region of Ghana.

In 2018, we partnered with Twitter Blackbirds (ERG) and AirBnB for two initiatives: AfroFuture Reads and AfroFuture Feeds. Through this partnership, we raised
$10,500 to renovate and remodel the Genesis School of Orphans In Jamestown, Greater Accra Region. The school was recently demolished, and the land sold, leaving
students to study under tents for the remainder of their last term. AfroFuture invited the African diaspora to aid students with school supplies and a stable
learning environment through monetary donations to help us collectivity reach our goal fostering the importance of “Quality Education.”
</item 93>

<item 94>
A timeline of Sam Altman’s firing from OpenAI — and the fallout (TechCrunch, 2023-11-18T20:16:46+00:00)
Timeline of Sam Altman’s firing from OpenAI

November 29

Microsoft gains a board observer

Microsoft will gain representation on the new initial board of directors in the form of a non-voting observer, OpenAI announced. It wasn’t immediately clear who
this observer might be — only that they won’t have an official vote in board business.

November 21

Sam Altman, OpenAI reach agreement on return as CEO and ‘initial’ new board

In a sudden late announcement, OpenAI revealed that it and Altman “have reached an agreement in principle” for him to return as the company’s CEO. In addition
to Altman’s return, its new “initial” board will include former Salesforce chief executive Bret Taylor, former US Secretary of the Treasury Larry Summers and
Quora founder Adam D’Angelo.

We have reached an agreement in principle for Sam Altman to return to OpenAI as CEO with a new initial board of Bret Taylor (Chair), Larry Summers, and Adam
D'Angelo.
</item 94>

<item 95>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
“Deployment of capital to China has been a bit more risky in terms of eventual outcome of investment decisions, given that lack of clarity.” But interest in
Japan has not only come about because of the push away from China, he adds.

Japanese companies are increasingly aligning themselves with the interests of shareholders in a way that once seemed unlikely. Part of that, he says, is
generational. Companies that replace their chief executive on five or seven year cycles now have leaders that reached their positions after the establishment of
Japan’s stewardship code (in 2014) and corporate governance code (2015). Many have a very different view of the role of a chief executive than their
predecessors did.

“I think that Japan, in terms of the unifying message that companies and the Tokyo Stock Exchange are sending out, now gives a lot more confidence about where
they are deploying capital,” says Neureiter. “So people looking at the region are finding Japan incrementally more attractive.
</item 95>

<item 96>
RA set to announce local as high-performance director – and how it could help land Schmidt as Wallabies coach (The Roar | Sports Writers Blog,
2023-12-11T22:30:02+00:00)
His appointment reflects RA’s desire to go down an administrative path rather than former coach of any standing like Millard would have offered.

Horne, who joined World Rugby in 2015 as a general manager of high-performance before moving into his current role, will sit at the top of the high-performance
tree, with the next Wallabies coach to report into him.

Advertisement

During his tenure with World Rugby, the Sydneysider has played an important role in setting up competitions, high-performance structures and pathways across
developing countries.

He also played a role in helping Super Rugby integrate Fiji Drua and Moana Pasifika into the competition.

Those successes played out in the recent Rugby World Cup, with Chili, Fiji, Georgia and Portugal delivering encouraging performances that positively reflected
World Rugby’s desire to spread and build the game. Horne briefly worked at Saracens as a general manger.
</item 96>

<item 97>
NMPA: Generative AI is ‘the greatest risk to the human creative class that has ever existed’ (Music Business Worldwide, 2023-11-30T21:28:50+00:00)
However, to get the clearest view of the direction the music industry would like to see things head, it might help to read the submission from the National
Music Publishers Association (NMPA).

The NMPA’s submission, dated October 30, 2023, pulls no punches.

It starts off by stressing that its membership – US music publishers major and independent – are “not opposed” to AI.

“There is widespread belief in the music industry that great benefits could come from generative AI systems that can assist human creators,” the NMPA states.

But then it goes for the jugular: “However, the development of the generative AI marketplace is marked by breathtaking speed, size and complexity. Hindsight may
well prove that there is no hyperbole in saying that generative AI is the greatest risk to the human creative class that has ever existed.”

“Hindsight may well prove that there is no hyperbole in saying that generative AI is the greatest risk to the human creative class that has ever existed.”
</item 97>

<item 98>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Noel P. Rabaja the strategy and transactions (SaT) service leader of SGV & Co.
</item 98>

<item 99>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
We’re on every platform. And the complexity is high. And the more people can upload content, and the more people can be heard, the greater the noise, which
means it’s harder to cut through the noise and sustain a career.”

But a label’s value is not just about building an artist’s career – it’s about sustaining it once that career is established as well, Kyncl explained.

“When they become established, it is also hard to remain at the top,” Kyncl said. “So their goals change. And again, we’re there to help with that.”

He added later that if you’re a music artist, “you need a team. You need an army behind you…. if you want a sustainable career, with repeatability and success.”
</item 99>

<item 100>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
Before Rogier launched MasterClass, he worked as a VC, and — through his connections — he received a $500,000 seed round before he even had an idea for a
company.

And on Chain Reaction, Jacquelyn interviewed David Pakman, managing partner and head of venture investments at CoinFund. Before CoinFund, David spent 14 years
at the venture capital firm Venrock. He also led the Series A and B rounds at Dollar Shave Club, which was acquired by Unilever for $1 billion. And, in 1991,
David co-created Apple Music when he was part of Apple’s system software product marketing group.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
</item 100>

<item 101>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
This has been evidenced by the 44% total return, including right to income, transaction fees and expected taxes, realised since acquisition on the [$440
million] Transaction.

“Furthermore, the Board and the Investment Adviser are committed to ensuring that this value is achieved for shareholders by a re-rating of the share price and
are determined to deliver on the ongoing opportunity of the Company.”Music Business Worldwide
</item 101>

<item 102>
62% of TikTok users in the United States pay for a music streaming service (report) (Music Business Worldwide, 2023-11-21T22:03:00+00:00)
One remaining – and major – potential pitfall for TikTok has to do with the rise in tensions between China and Western countries.

Amid concerns that parent company ByteDance may be sharing TikTok user data with the Chinese government, numerous governments – from the US to the European
Union to Australia – have banned the app from government-issued devices.

A small number of jurisdictions have banned or are attempting to ban TikTok altogether, including Montana and, most recently, Nepal.

Cinq Music Group’s repertoire has won Grammy awards, dozens of Gold and Platinum RIAA certifications, and numerous No.1 chart positions on a variety of
Billboard charts. Its repertoire includes heavyweights such as Bad Bunny, Janet Jackson, Daddy Yankee, T.I., Sean Kingston, Anuel, and hundreds more.Music
Business Worldwide
</item 102>

<item 103>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
During the Congressional budget hearing, Finance Secretary Benjamin Diokno optimistically provided updates on the government’s fiscal and revenue collection
performances and presented sources of funding for the national budget. Tax revenue is projected to increase from P3.5 trillion in 2023 to P6.5 trillion in 2028,
while non-tax revenues are expected to decline from P191 billion in 2023 to P184 billion in 2028, Diokno told the Philippine News Agency (pna.gov.ph, Aug. 10).

Diokno said the Finance department aims to gradually reduce net financing or new debt from P1.42 trillion in 2022 to P1.22 trillion in 2024, which will help
bring the country’s debt-to-GDP ratio to almost below 60% by 2025. And yet, “We worry about our debt-to-GDP ratio in the Philippines, as it stands at about 63%
and that’s a little high for us and it is not ideal,” President Ferdinand Marcos, Jr.
</item 103>

<item 104>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
which they were not open to before. And they just created this incredible tidal wave. And these things happen in waves, ebb and flow.

“So I think it likely is slowing down a little bit, but that’s okay. Because it makes the multiples come down a little bit more.”

“I think what happened in the last 15 years is incredible. They had literally zero people in the subscription model and now we have 700 million people in the
world in the premium experience.” Robert Kyncl, Warner Music Group

In other words, Warner Music can go out and buy more if the multiples are low enough?

“Of course. We are in the business of buying catalogs, obviously. We have the publishing catalog of David Bowie, for instance, which we bought a few years ago.
So yeah, we are in that business.
</item 104>

<item 105>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
Psagot recently completed the sale of one third of its mutual funds business and its entire portfolio management business to Kessem, of The Phoenix Holdings
group, for NIS 200 million. The sale of the mutual funds will yield a gain to Psagot of NIS 90 million, which will be posted in it fourth quarter financials.
That amount is equivalent to the entire company’s current market cap, which, if you will, means that the rest of its business is valued at zero.

"There’s a considerable difference between commercial centers and the world of finance," a capital market player says. "People think that if they are good
managers, they can manage anything, but that isn’t necessarily so. To succeed in the capital market you have to be able to bring in the best investment managers
and create DNA in the organization. There are many elements that are not similar to real estate or retailing, and the mere fact that a person has financial
insight doesn’t mean success on the capital market.
</item 105>

<item 106>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
But last month something else happened that, we hear, effectively scuppered any chance that Sony Music would get involved with ‘Dream Track’ at this juncture.

On October 30, Google – the parent of YouTube within Alphabet Inc. – issued a filing with the US Copyright Office that outlined its core position on ‘Artificial
Intelligence and Copyright’.

The contents of this document have caused some alarm at Sony Music HQ.

What was in the Google document?

You may have read on MBW last week that Ed Newton-Rex – a generative AI pioneer, but also a published composer – decided to quit his role at Stability AI over
concerns over the company’s position on “fair use” within its own recent US Copyright Office filing.

‘Fair use’ is, as it sounds, the argument that there are cases where copyrighted material can be used and even replicated that are, well, fair enough.
</item 106>

<item 107>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
More broadly, you might ponder a bigger question.

When the day comes that YouTube asks the world’s biggest superstars to wholeheartedly embrace ‘Dream Track’, will Google’s recent US Copyright Office filing
give said superstars – and their record companies – pause for thought?

JKBX (pronounced "Jukebox") unlocks shared value from things people love by offering consumers access to music as an asset class — it calls them Royalty Shares.
In short: JKBX makes it possible for you to invest in music the same way you invest in stocks and other securities.Music Business Worldwide
</item 107>

<item 108>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
So there’s lots of growth there. And then there is the price elasticity optimization in mature markets.”

That last point is a reference to the price hikes seen among all the major music streaming services over the past year or so, and the growing belief within the
music industry that streaming price hikes will be sustained – as evidenced recently by Deezer’s second price hike in a year.

Credit: QuiteSimplyStock/Shutterstock 3) The hot music rights acquisitions space is ‘likely slowing down a bit’

The second half of 2022 saw a notable slowdown in music rights acquisitions, a phenomenon that some blamed on higher interest rates and the reduced liquidity
that came with them.

Although there has been something of a rebound this year, in Kyncl’s view, there is still a slowdown in this space – though that might be good for Warner Music
Group.

“I think what happened was there was an opening where artists and songwriters were suddenly open to selling catalogs.
</item 108>

<item 109>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
She had been by Barnett’s side throughout a run of success at CMG over multiple years – via artists like Sam Smith, Halsey, Paul McCartney, and Lewis Capaldi,
as well as transformative deals like a JV between Motown (then part of CMG) and Quality Control.

In actuality, Jubelirer’s immediate ascension to running CMG was not forthcoming. Instead, Barnett was succeeded in December 2020 as Chairman/CEO of the label
group by Jeff Vaughn, a fast-rising exec who’d previously impressed as a data-and-socials-savvy A&R at Mike Caren’s Artist Partner Group (APG).
</item 109>

<item 110>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
They have their own local repertoire to work on.

A good case in point is Doechii’s What It Is, which is platinum in the U.S. and has surpassed 1.1 billion worldwide streams so far. Our team instigated
innovative digital strategies through TikTok in Nigeria, then Kenya, which in turn prompted a reaction in the Philippines, then to China with Douyin.

Within a few weeks, there were 1.5 million daily ‘creates’ [using the artist’s music] across those platforms.

“A big reason for our early emphasis on international is to start the process of building revenue streams as early as possible. I’m talking about brand building
and direct-to-fan monetization.”

A big reason for our early emphasis on international is to start the process of building revenue streams as early as possible.
</item 110>

<item 111>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
Around the same time, Musk, who had co-chaired its board with Altman, resigned from the board in a move that OpenAI said would eliminate a “potential future
conflict for Elon” due to Tesla’s work on building self-driving systems.

While OpenAI’s board has preserved its nonprofit governance structure, the startup it oversees has increasingly sought to capitalize on its technology by
tailoring its popular chatbot to business customers.

At its first developer conference last week, Altman was the main speaker showcasing a vision for a future of AI agents that could help people with a variety of
tasks. Days later, he announced the company would have to pause new subscriptions to its premium version of ChatGPT because it had exceeded capacity.

Altman’s exit “is indeed shocking as he has been the face of” generative AI technology, said Gartner analyst Arun Chandrasekaran.
</item 111>

<item 112>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Jubelirer and co. have been putting both to good use ever since.

Two years on, Jubelirer’s CMG hasn’t only returned to calmer waters – with US market share YTD in the high-5% region – it’s also achieved some glittering
successes while priming a promising array of new talent.

A key example: CMG, along with its colleagues at Capitol UK and the artist’s team, has been behind the Grammy-winning global smash that is Sam Smith’s Unholy
(an unapologetically ribald banger from a singer who refuses to be pigeonholed as a sweet balladeer).

CMG has also been a crucial partner, alongside Elliot Grainge‘s 10K Projects, in the rise of Ice Spice.
</item 112>

<item 113>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
For the energy sector in particular, amendments to the PSA are envisioned to help raise the capital needed to speed up the energy transition of the country to
renewables.

In addition, the Regional Comprehensive Economic Partnership (RCEP), a trading bloc that encompasses the ten members of the Association of Southeast Asian
Nations (ASEAN) and the ASEAN Plus One Free Trade Agreement (FTA) partners Japan, China, South Korea, Australia, and New Zealand, is already in force for the
Philippines, helping ease market access through trade and investment rules and supporting global and regional supply chains. The Philippines can potentially
position itself as a regional manufacturing hub if the right incentives and policy measures are put in place to encourage local and foreign investors to
participate. Together, trade and investment are expected to play an important role in attaining economic transformation, the second goal of the PDP.

HUMAN CAPITAL AND INFRASTRUCTURE

The ability of people to take advantage of market opportunities arising from investment rests on human capital.
</item 113>

<item 114>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
To be fair to Google, its submission does make note of the importance of US copyright law, including when applied to generative AI, striking “the right balance
between the legitimate interests of rightsholders and the equally legitimate interests of the public and succeeding generations of creators”.

Yet it could clearly be argued that Google’s take on copyright “harvesting” by generative AI models sits in odd contrast to the copyright-related reassurances
that YouTube has been careful to make to the music industry during the pre-development, development, and trial launch of ‘Dream Track’.

A final thought…

MBW’s sources close to Sony Music were keen to point out that the company’s general ongoing relationship with YouTube and YouTube Music is a harmonious one.

(YouTube is, after all, now the second largest commercial partner of the major record companies – with a stated ambition to catch up with Spotify in the years
ahead.
</item 114>

<item 115>
SBF Trial: The latest updates from the FTX collapse’s courtroom drama (TechCrunch, 2023-10-06T17:22:02+00:00)
He, like many of SBF’s former colleagues, opted to cooperate with authorities and testified that SBF asked him to create a theoretical “legal justification” for
the use of billions in consumer funds just days before FTX filed for bankruptcy.

Robert Boroujerdi, managing director of the hedge fund Third Point, testified about his experience working with SBF and FTX, in a partnership that ultimately
resulted in a $60 million investment and a lack of awareness about the special relationship between Alameda Research and FTX. Had he known of such a
relationship, he testified that Third Point would not have invested in FTX in the first place.

And earlier in the week, a University of Notre Dame professor who helped the government prosecution of Enron and WorldCom, Peter Easton, testified about what he
uncovered after tracing the flow of billions of dollars between Alameda Research and FTX.
</item 115>

<item 116>
Europe’s artists and labels could lose $137m annually to US recorded music rightsholders if EU law isn’t changed, trade groups warn (Music Business Worldwide,
2023-11-29T20:55:14+00:00)
Their stance is costing the world music economy hundreds of millions a year.” Helen Smith, IMPALA

In its 2020 ruling, the CJEU made it clear that the EU legislature has the power to change this by rewriting the directive governing copyright payments.

“It is for the EU legislature alone, which has exclusive external competence in the matter, to decide on such a limitation,” the court stated following the
ruling.

The artists’ groups noted in their statement on Tuesday that the European Commission “has on several occasions acknowledged concerns about the impact of the
ruling and made clear its intention to find a balanced solution. But a solution has yet to be proposed.”

“It is the EU’s responsibility to prevent European artists and producers losing millions every year to the USA, which has chosen not to protect these rights. A
proposal is needed now to restore legal certainty, safeguard cultural diversity and European sovereignty,” Smith said in the statement.
</item 116>

<item 117>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Additionally, he was promised that Alameda had no preferential treatment on the FTX platform, even though the hedge fund was one of its top traders. Huang said
he was concerned about FTX's lack of a board of directors, but he eventually invested anyway. During cross-examination, Huang said Paradigm pressed
Bankman-Fried on the board issue and was told he didn't want investors as directors but he did plan on having a board with experts. — CNBC's Dawn Giel
contributed to this report.
</item 117>

<item 118>
Sony Music has issued nearly 10,000 deepfake takedowns… and other things we learned from Dennis Kooker’s speech about AI (Music Business Worldwide,
2023-11-30T21:28:03+00:00)
As reported by MBW last week, Universal Music Group submitted its response to the USCO. Unsurprisingly, amongst the highlights of UMG’s submission was the
rejection of the notion that using copyrighted material to train LLMs is “fair use”.

In his speech on Wednesday, Kooker commented directly on the flurry of submissions to the USCO from the tech industry at the end of October.

In what may have been a nod to Google’s filing and “fair use” position, Kooker told Senators that “based on recent Copyright Office filings it is clear that the
technology industry and speculative financial investors would like governments to believe in a very distorted view of copyright”.

He added: “[That view is] one in which music is considered fair use for training purposes and in which certain companies are permitted to appropriate the entire
value produced by the creative sector without permission, and to build huge businesses based on it without paying anything to the creators concerned.”
</item 118>

<item 119>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
The National Government plans to raise more revenue to finance the country’s socio-economic needs, largely through a progressive and simplified tax system, more
efficient and effective tax collection measures through digitalization and, to some extent, from policy measures such as value-added tax on digital service
providers and excise tax on sweetened beverages and junk food.

Achieving fiscal stability presupposes the sustainability of fiscal policy, and fiscal stability helps “crowd in” private investment.

PRICE STABILITY AND INFLATION

In his second State of the Nation Address (SONA), President Ferdinand Marcos, Jr. singled out inflation as the country’s most pressing problem. In the first
nine months of 2023, inflation averaged 6.6% — far above the upper end of the target range of 2-4% set by the BSP. If left unchecked, inflation could undermine
growth. Not only does this increase costs to organizations, but it also sets in motion second-round effects as workers start demanding higher wages,
consequently increasing business costs and discouraging investments.
</item 119>

<item 120>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
In perhaps the most unexpected tech news of the year, billionaire and AI evangelist Sam Altman has been ejected from his CEO role at OpenAI by the company’s
board after an apparent vote of no confidence. Its exact wording in a release issued this afternoon: Altman’s “departure follows a deliberative review process
by the board, which concluded that he was not consistently candid in his communications with the board, hindering its ability to exercise its responsibilities.”

What the hell is happening at the most hyped company in the world?! Here are some totally speculative theories that occurred to us and others around the web.

1. Did Altman circumvent the board in a major deal?

Based on the board’s language and the way these giant tech companies work, this is the prevailing theory floating around right now. “Not consistently candid” is
a very diplomatic way of saying Altman lied.
</item 120>

<item 121>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
It is easy to lie with words and harder to lie with money. Bankman-Fried went around telling people that he wanted to make a lot of money to give it away, an
idea of the Effective Altruism movement that Bankman-Fried affiliated himself with — but the amount of money he funneled to his Paper Bird vehicle alone was ten
times the size of his philanthropic spending as outlined by Easton. And it was all vastly outweighed by his investments — the places where he could prove he was
very smart by investing in the right companies early.

And in brief, explosive testimony, former FTX lawyer Can Sun demonstrated what Bankman-Fried’s tactic was. During the days in November when the exchange
imploded, Bankman-Fried was trying to raise money from Apollo, the private equity group. Apollo wanted an explanation for what had happened, and so
Bankman-Fried came to Sun to ask him to come up with justifications for the missing funds.
</item 121>

<item 122>
How the conspiracy-fueled Epoch Times went mainstream and made millions (Hacker News, 2023-10-16T03:41:24+00:00)
Epoch Times representatives also deny an affiliation with Falun Gong, despite the two groups’ clear financial and organizational ties: The Epoch Times board
members and most staff are Falun Gong practitioners. The nonprofits behind The Epoch Times and Friends of Falun Gong, the movement’s advocacy organization,
share executives and provide grants and services to each other, according to tax filings. And the newspaper, along with a digital production company and the
heavily advertised dance troupe Shen Yun, make up a nonprofit network that the leader of the religious movement calls “our media.”

Li Hongzhi during an interview in New York in 1999. Henny Ray Abrams / AFP via Getty Images

In 2009, Li Hongzhi came to speak to his followers, volunteers who worked at The Epoch Times’ offices in Manhattan. Li’s instructions for the group were simple.
They needed to reach people outside of the Falun Gong religious community. And they needed to make money. A lot of it.
</item 122>

<item 123>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Income multipliers and principal protection are common features of equity-linked MLDs. In the former case, the MLDs can generate a return that is a multiple of
the underlying index’s return. This increases the likelihood of a higher overall return for a more minor market movement. The latter option safeguards the
principal (up to the face value of the debenture) in the event of an adverse market movement. This feature allows even investors with a moderate risk tolerance
to easily participate in the market.

From the discussion above, it is amply evident that HNIs have various alternative avenues to grow their wealth. The distinct value proposition of AIF, PMS, and
MLDs, with unique features, distinctive risk-return profiles, and low correlation with traditional asset classes, makes them genuinely deserving of a place in
the portfolio of every HNI. Before investing, investors should conduct thorough research to understand how these investment options work. It’s important to
consider the past track record and management team before making investment decisions.
</item 123>

<item 124>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
60 Minutes got rightly community noted here. How is it that SBF is _still_ getting super positive media coverage when the media has nothing good to say about
the founders that have actually created things and brought value into the world? https://t.co/VPV1ORVHqf — tobi lutke (@tobi) October 2, 2023

The germination of “Going Infinite” sounds as unlikely as the story of SBF himself.

In an interview broadcast yesterday on 60 Minutes, Lewis, the famed chronicler of financial adventure and misadventure — his books include “Liar’s Poker,”
“Moneyball” and “The Big Short” — said that he didn’t set out to write a book about SBF. Rather, Lewis claims he was introduced to him in early 2021 by a friend
who wanted to back FTX. Before any financial commitment, that friend asked Lewis to meet the young billionaire — both lived in Berkeley — to “evaluate his
character.”
</item 124>

<item 125>
Sex, Signal messages, and sabotaging FTX's code: SBF execs and Bahamas roommates tell all in court (Cnbc | World Business News Leader,
2023-10-06T20:17:00+00:00)
Still, Yedidia said he trusted Bankman-Fried and Ellison to "handle the situation." On cross-examination, Christian Everdell, Bankman-Fried's attorney, focused
on how Yedidia was the one responsible for developing and reviewing the code.



He asked about the long hours employees worked and Yedidia's concern for Wang being near burnout. That resulted in Yedidia instituting a rule to not wake Wang
at night for bug fixes because he needed sleep. Everdell also drilled Yedidia on his high level of compensation in his less than two years at FTX. His base
salary was between $175,000 and $200,000, but he received multiple bonuses of more than $12 million in cash and company equity. Yedidia said he's now teaching
math — geometry and algebra — at a high school.
</item 125>

<item 126>
Europe’s artists and labels could lose $137m annually to US recorded music rightsholders if EU law isn’t changed, trade groups warn (Music Business Worldwide,
2023-11-29T20:55:14+00:00)
“Unless this error is fixed, EU member states will not be able to continue applying the longstanding principle of material reciprocity in the payment of
broadcast and public performance royalties on sound recordings from non-EU countries,” the artists’ groups said in a statement issued on Tuesday (November 28).

The reciprocity principle “has proven vital in raising the level of copyright protection across the globe for decades,” the statement added.

”A devastating transfer of over €125 million [USD $137 million] every year out of Europe is on the horizon,” IMPALA Executive Chair Helen Smith said this past
March.

“We have been calling on the European Commission to address this since the ruling came out in September 2020, but despite some initial positive signs last year
the silence in recent months has been deafening.”

“We call on the EU to act and also exert increased trade pressure on the USA to raise their level of [copyright] protection. Their stance is costing the world
music economy hundreds of millions a year.”
</item 126>

<item 127>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
But what was maybe more surprising – for a techie like Kyncl, anyway – was his rational, level-headed explanation for why traditional music labels continue to
be relevant, and continue to thrive, in the current music ecosystem.

With the arrival of digital platforms, including open ones like YouTube and SoundCloud – and with the proliferation of indie music distribution platforms like
DistroKid and TikTok’s SoundOn – it’s inevitable that music biz observers from the world of tech like to speculating about the possibility that music labels
could, in the long-term, be headed for irrelevance.

In a world where anyone can record music using a desktop audio workstation (DAW) and upload it direct to YouTube, or to Spotify via a distribution platform,
labels have little left to do, the argument goes.

Kyncl offered strong a counterpoint to this argument at Code Media, drawing a parallel between music labels today and the advertising industry a decade or two
ago.
</item 127>

<item 128>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
To progress this ‘incubator’, YouTube said it was working behind the scenes with a number of UMG-affiliated artists;

and jointly announced that the video platform was launching an – a program by which new tools and innovations will be developed at YouTube in close conjunction
with artists and the music biz. To progress this ‘incubator’, YouTube said it was working behind the scenes with a number of UMG-affiliated artists; Also in
August, YouTube publicly committed to three principles/pledges behind its development of music-based generative AI tools . These pledges promised “appropriate
protections… for music partners who decide to participate” in said tools. They promised “invest[ment] in the AI-powered technology” that, amongst other things,
would help YouTube “protect our community of viewers, creators, artists and songwriters… [from] trademark and copyright abuse” .
</item 128>

<item 129>
Investment options for high networth investors (Business Line, 2023-10-28T14:42:28+00:00)
Their business valuations grow exponentially as they mature and enter the late-stage or pre-IPO stage. The mid-stage PE fund allows investors to participate in
the growth of such companies.

c) Late-stage or pre-IPO funds: Pre-IPO funds allow investors to invest in mature companies preparing to list on the stock exchange. Such funds build a
portfolio of companies about to go public and plan to exit them after their anticipated blockbuster listing, which can magnify returns in a relatively short
period. Such funds gained immense popularity after the 2020 stock market rally that witnessed the blockbuster listing of some of the popular IPOs of B2C
companies.

d) Hedge funds: These funds invest in both publicly traded and unlisted stocks. They manage their funds using long-only and long-short strategies, with the
latter allowed to use complex derivative techniques to hedge the portfolio. The specialty of long-short funds is that they try to optimise returns in every
market situation. Hence, they tend to rise and fall lower than their peers.
</item 129>

<item 130>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
There are a few clues in HSF’s latest public statement to this end, perhaps including its rare – not to mention conspicuous – mention of HSM being
“majority-owned by funds managed and/or advised by Blackstone“.

In addition, today’s statement is also a clear signal from the HSF board that it has understandable concerns over the now-infamous ‘discount rate’ used by
Citrin Cooperman to value HSF’s portfolio (as MBW covered in depth through here).

Citrin Cooperman continues to stick to an 8.5% discount rate in its valuations, despite interest rate rises over the past 12-18 months – and has long refused to
move this 8.5% figure upwards to, say, 9% or 9.5%.

If Citrin Cooperman ever did raise this discount rate, the independent valuation of Hipgnosis Songs Fund’s portfolio would, in turn, instantly fall.
</item 130>

<item 131>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
Congress enacted Republic Act 7875, known as “The National Health Insurance Act of 1995,” which created PhilHealth. We are hoping some members of Congress would
file a Universal Education Financing Law which would create PhilEd.

Dr. Victor S. Limlingan is a retired professor of AIM and a fellow of the Foundation for Economic Freedom. He is presently chairman of Cristina Research
Foundation, a public policy adviser and Regina Capital Development Corp., a member of the Philippine Stock Exchange.
</item 131>

<item 132>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
What’s happened?

MBW Explains is a series of analytical features in which we explore the context behind major music industry talking points – and suggest what might happen next.
MBW Explains is supported by JKBX , a technology platform that offers consumers access to music royalties as an asset class.

As we said last week: Welcome to the future.

Seven days ago (November 16), YouTube unveiled a revolutionary new experiment – ‘Dream Track’ – enabling creators to clone the vocals, via AI tech and with
official consent, of well-known stars.

Charlie Puth’s voice is on there. John Legend’s voice is on there. Demi Lovato’s voice is on there.

In fact, the voices of a number of well-known recording artists signed to Warner Music Group and Universal Music Group – or labels within each major – are on
there.
</item 132>

<item 133>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
And it was an incredible new revenue stream for everyone. AI is that with new super tools.”

Kyncl was referring to YouTube’s Content ID system, which scours uploaded videos for copyrighted content (video and audio), then offers the copyright owner the
option to monetize that video, or to request that it be taken down. The innovative system has essentially allowed YouTube users to upload content without paying
much attention to copyright, while ensuring that copyright owners are paid.

When it comes to the proliferation of AI, “we need to approach it with the same thoughtfulness, and we have to make sure that artists have a choice,” Kyncl
added.

And he made it clear that, in his view, simply rejecting AI and fighting against it is not an option.

“You have to embrace technology, because it’s not like you can put technology in a bottle. The genie is not going back.”
</item 133>

<item 134>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
MBW’s World Leaders is a regular series in which we turn the spotlight toward some of the most influential industry figures overseeing key international
markets. In this feature, we speak to Alejandra Olea, Managing Director, Americas at Believe. World Leaders is supported by PPL.

There is no mistaking the global music biz’s biggest breakthrough independent hit of the past few months.

Spanish artist Iñigo Quintero’s Si No Estás rose to the top of Spotify‘s Global Top 50 in late October – and has stubbornly refused to leave the upper reaches
of digital charts ever since. (Even amongst the early December onslaught of Christmas standards in Spotify’s flagship global chart, the Spanish-language track
currently remains comfily snuggled in at No.7.)

To date, having only been released on September 23, Si No Estás has racked up over 330 million plays on Spotify, and over 100 million on YouTube.
</item 134>

<item 135>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
(I was going to write this up next week, so thanks OpenAI board for eating my lunch.)

If you were the board and facing the mounting accusations that your product was built on a dataset that includes thousands or millions of copyrighted works —
and your CEO had systematically downplayed the potential liability there — how would you feel? I’d feel very hurt.

But again, if copyright liability was the reason, it seems unlikely that the board would promote the CTO. Presumably, OpenAI’s Chief Science Officer Ilya
Sutskever would also have been in the know, and he’s still on the board.

7. Did CTO Mira Murati launch a coup?

Probably not — she seems cool, and anyway what CTO wants to be CEO? Mira, answer my email!

8. Was it a “personal matter”?

When someone is kicked out in a hurry, it’s not uncommon that there was some kind of unprofessional behavior in the workplace. Some CEOs get a pass on things
like having kids with direct reports, but not all.
</item 135>

<item 136>
Psagot worth 80% less since Rani Zim bought it (Globes English | Israel Business Arena, 2023-11-05T13:10:32+00:00)
It looks sexy and glittering from the outside, but you have to understand how this sector works."

Psagot’s business has been growing, but it is not managing to translate this into profits. Its mutual funds took in NIS 1.4 billion in October, and NIS 7
billion in the year to the end of October, which means that it has NIS 43 billion under management. Most of the incoming money, however, went into money market
funds, a product with negligible management fees and low profits.

Psagot posted a loss of NIS 27 million for the first half of 2023, which is largely attributed to its non-bank credit business, an activity begun before Zim
acquired the company. About six weeks ago, Psagot sold control of its main holding in this area, AppliCheck, to its founder, Meny Guy, and now holds 20% of that
company.

So what will happen now?
</item 136>

<item 137>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
Some CEOs get a pass on things like having kids with direct reports, but not all.

Altman also has three siblings, and his younger sister Annie has publicly accused him of abuse. We have no way of evaluating these allegations, which involve
private matters.

Our read on the board’s language in dismissing Altman, however, is that it was not a legal or personal problem that provoked the action, but a professional or
business one.

We probably won’t know the full truth on this for a long time, as the characters in the drama are likely to be NDA’ed up. Per various whispers and leaks, an
all-hands meeting about the situation this afternoon didn’t produce any revelations beyond banal reassurances that the company is fine and they’ll get a fresh
CEO soon. Expect to hear a lot of rumors before we hear the real thing.
</item 137>

<item 138>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
Hipgnosis Songs Fund (HSF), the UK-listed music rights fund, looks likely to hold its all-important 2023 ‘continuation vote’ on Thursday, October 26, according
to an announcement from the firm today.

Why’s that ‘likely’ rather than ‘definitely’? Because there’s still a possibility it might get bumped into November – the reasons for which we’ll get into later
in this article.

The ‘continuation vote’ will take place at HSF’s Annual General Meeting (AGM), and will see the firm’s shareholders vote on whether to keep the entity going as
a closed-ended investment entity i.e. a publicly-traded bundle of music rights.

How will that vote go? Obviously we don’t know yet – and there’s the small matter of a $440 million transaction looming that could potentially influence things.
</item 138>

<item 139>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
And I’m really glad you mentioned the TikTok-in-2023 wrap-up. Overall, Capitol was the top-performing label across the global and US lists, which tells yet
another facet of our success story.

What were your biggest priorities for change on day one as Chair of Capitol Music Group – and what do they tell us more generally about modernized major label
groups in 2023?

First, signing a truly diverse array of new artists, with specific attention on building a strong presence in hip-hop and R&B. Our President of A&R, Jeremy
Vuernick, has been crucial to working with me in this regard, as well as overseeing the making of our records. The company hadn’t been consistently competitive
in these areas for a very long time, and, remember: Motown had been spun off on its own long before I took the reins of the company.
</item 139>

<item 140>
NMPA: Generative AI is ‘the greatest risk to the human creative class that has ever existed’ (Music Business Worldwide, 2023-11-30T21:28:50+00:00)
MBW Reacts is a series of analytical commentaries from Music Business Worldwide written in response to major recent entertainment events or news stories. MBW
Reacts is supported by JKBX , a technology platform that offers consumers access to music royalties as an asset class.

Legislators and regulators around the world are grappling with how to address the many issues that have emerged since AI technology “went mainstream” about a
year ago.

In the US, one of the key efforts on that front is being spearheaded by the US Copyright Office, which this past summer issued a call for submissions on the
issue of AI and copyright. The goal is for the USCO to put together a study to ”help assess whether legislative or regulatory steps in this area are warranted.”

Numerous businesses involved in AI, and those with substantial copyright holdings, have submitted their thoughts on the issue, including Universal Music Group
and AI developer Anthropic.
</item 140>

<item 141>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
One factor potentially making the future termination of HSM as HSF’s investment advisor less likely? MBW understands that, in such a scenario, HSM would have a
first-refusal option to acquire HSF’s copyright portfolio – and could potentially turn to Blackstone (i.e. the backers of Hipgnosis Songs Capital) to find the
money to pull off such an acquisition.

Why the $440 million offer is connected to the date of HSF’s ‘continuation vote’

While HSF shareholders are considering the $440 million offer from HSC to buy the 29 catalogs, other non-Hipgnosis companies are also being invited to make bids
for the same portfolio.

Those bids are enabled by a ‘go-shop’ clause in the HSF/HSC proposal that allows the HSF board to consider these non-Hipgnosis approaches for a limited period
(until 11.59pm on October 23, to be precise).
</item 141>

<item 142>
‘AfroFuture’s vision is to bring African art, cuisine, fashion, and music to a global audience.’ (Music Business Worldwide, 2023-10-30T20:29:31+00:00)
We’ve seen incredible success with our South Africa events with over 1,000 attendees in 2022 and in 2023. In New York, we’ve partnered with some incredible
brands like Positive Vibes Only (PVO) and Days Like This (DLT) to create fresh and fun events for our dedicated audiences to enjoy in the States.

If there was one thing you could change about the music industry, what would it be and why?

The one thing I would change about the music industry is to focus on the product rather than the profit. Profit as a metric has lowered the caliber of the
content we consume. I feel like it has diluted the purity of music.

What advice would you give to an aspiring entrepreneur in the music industry?

My advice to an aspiring entrepreneur would be to remain true to your purpose and to always be authentic.
</item 142>

<item 143>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
if you want a sustainable career, with repeatability and success.”

Here are three other things we learned from Kyncl’s talk at the Code Conference…

Credit: Tatiana Shepeleva / Shutterstock 1) Music will feel the impact of AI before other industries do – ‘within the next year’

Kyncl predicted that the music business will be out ahead of other industries when it comes to exploiting the potential of AI, and it will also – out of
necessity– be ahead on the issue of how to regulate and monetize the use of AI by non-rights-holders.

“Music – because it’s so broadly distributed and it’s so well aligned with the internet, because it’s short format, it lends itself to recommendations, it’s on
all platforms – is generally first in most transformations and most innovations. So it digitizes first,” he said.

“Whatever happened to the music industry 20 years ago is starting to happen in the movies and TV shows now.
</item 143>

<item 144>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
Large global funds are not the only ones to have had their interest in Japan piqued, says Keith Truelove, head of global markets at UBS Securities Japan.

“There is still a lot of dry powder on the sidelines,” he observes. “There is a lot of interest in Japan from family offices and from high net worth individual
investors, who value wealth preservation more highly than institutional investors — it’s really taking off now.”

“They took their time to decide if it was safe to invest in Japan again, because they need to get confidence in the idea that the Japan story will be more
sustainable this time,” Truelove adds. He notes that Japan has offered investors a number of false-dawns over the years, and the bar for deciding that ‘this
time is different’ remains high.

One of the most significant changes, say asset managers, is the fundamental shift in the way global funds now look at China.
</item 144>

<item 145>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
It will also promote a green and blue economy coupled with improved governance to guarantee long-term climate and disaster resilience.

BUILDING RESILIENCE THROUGH SUSTAINABLE DEVELOPMENT

Coming off from the pandemic and with the current global economic climate, it is opportune for the government to proactively drive for actionable policies and
programs that focus on building the resiliency of the economy through sustainable development with greater emphasis given to addressing climate change.

Navigating external and domestic economic headwinds will not be an easy feat for the administration, but the private sector will be an important catalyst for
sustainable development. With the private sector sharing industry knowledge, resources and potentially even leading certain socio-economic programs and projects
of the National Government, it is to be hoped that AmBisyon Natin 2040 of long and healthy lives for Filipinos that are strongly rooted, comfortable, and secure
will be achieved.

This article is for general information only and is not a substitute for professional advice where the facts and circumstances warrant. The views and opinions
expressed above are those of the author and do not necessarily represent the views of SGV & Co.
</item 145>

<item 146>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
PhilEd will be the “bastonero” or project manager, managing the project as well as mobilizing government support and assistance.

FAPE or the Fund for Assistance to Private Education was a part of the Special Fund for Education set aside by the American government in 1963 from the surplus
funds authorized by the War Damage Act of 1962 and organized under Executive Order 156 issued by President Ferdinand Marcos on Nov. 5, 1968.

From the initial seed money of $6,154,000 or P215 million (based on the 1968 peso to dollar exchange rate), the FAPE fund in 55 years had barely grown to P277
million. In contrast the trustees managing the fund have expanded their services, basically as service provider to the DepEd. As a consequence, it has been spun
off as a separate organization, the Private Education Assistance Committee (PEAC).
</item 146>

<item 147>
Inside the Man United takeover and it’s anything but smooth sailing for Sir Jim Ratcliffe as he seeks board vote (TalkSport, 2023-10-18T21:30:00+00:00)
As and when it does get as far as a vote, Ratcliffe can be confident it will be ratified seeing as half of the 12-strong board are members of the Glazer family
and in the event of a split vote, Joel and Avram as co-chairmen will have the deciding say.

Even once the final deal is agreed, it is likely to take at least a couple of months for Ratcliffe to pass the Premier League’s owners and directors test, which
has been made more stringent since Portsmouth became the first top-flight side to go into administration in 2010.

5 Ratcliffe, one of Britain's wealthiest men, previously tried to buy Chelsea

WHAT DOES THE FUTURE LOOK LIKE UNDER RATCLIFFE’S INEOS GROUP?

Ratcliffe is demanding an executive role and overall control of day-to-day football matters and plans to appoint his own sporting director, with former
Tottenham and Southampton transfer guru Paul Mitchell one of the main names in the frame.
</item 147>

<item 148>
In the end, the FTX trial was about the friends screwed along the way (The Verge, 2023-10-26T12:00:00+00:00)
A substantial chunk had been spent on various investments, including in the celebrity-connected venture firm K5, trading firm Modulo (co-founded by one of
Bankman-Fried’s ex-girlfriends), and AI company Anthropic.

Another $413 million had gone directly to Bankman-Fried himself, through his wholly-owned company Paper Bird. “Outflows to insiders,” which suggested Singh’s
not-quite-loans were included, was $192 million; real estate was another $228 million; and the donations to Gabe Bankman-Fried’s Guarding Against Pandemics,
combined with the philanthropy from the FTX Foundation, totaled less than $40 million.

It is easy to lie with words and harder to lie with money.
</item 148>

<item 149>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
They want to keep ownership of their masters, and get better economics.

This level of agility is at the very core of Believe’s structuring: from self-releasing services with TuneCore, to more premium services with Believe Label and
Artist Solutions or Artist Services Solutions, we pride ourselves for being able to accompany talents like Iñigo at all stages of their development, from being
emerging acts, all the way to becoming top charting artists.

Can we read anything into the fact that Inigo is Spanish, and how the trend identified above (i.e. Latin American artists having hits without being on major
record company deals) is starting to spread to different corners of the world and different genres? We just had RAYE enjoying gobal success independently with
Escapism, and in the US earlier this year there was of course Oliver Anthony going to No.1 on the Billboard Hot 100…

For many years now, Latin artists have been paving the way for deals that bring them more control, transparency, and better economics.
</item 149>

<item 150>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
In response, Hipgnosis Song Management issued its own statement today: “Hipgnosis Song Management has fulfilled its duties to [HSF] with respect to both the
independent valuation and preparation of the interim results in a timely and efficient manner.

“Notwithstanding the Board’s decision to delay publication of the interim financial statements, [we] will continue to work in a constructive manner to support
the interests of the Company and its shareholders.”

The oddest thing about all of this? Citrin Cooperman’s valuation of Hipgnosis Songs Fund is, according to HSF’s own company documentation, appointed and
overseen… by the HSF board.

See this line, in every annual and interim report from HSF so far (bolding MBW’s own): “Portfolio Independent Valuer… Citrin Cooperman Advisors LLC, formerly
Massarsky Consulting, Inc., [is] appointed by the Board to independently value the Company’s Catalogues within the Portfolio.”
</item 150>

<item 151>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
We worked with them on a bold and innovative Lil Yachty alternative album, and we’re all looking forward to new music from Lil Baby next year. Offset not only
made a great album – I expect Grammy nominations for him next year – he really puts the work in, day-in, day-out.

“Music is music, and genres shouldn’t be defined by color. In fact, this business really needs to change its definition of “pop” music. There seems to be real
confusion there; we should be calling any music that streams in volume, “pop” music.”

I knew that if we were going to make significant inroads with hip-hop and R&B company-wide, we needed experts in those areas and fresh perspective on our
executive team.
</item 151>

<item 152>
Power struggle in one of Canada’s wealthiest clans has sister accusing chairman brother of ‘vendetta’ (Fortune, 2023-10-12T22:22:46+00:00)
Two members of the billionaire family that controls Rogers Communications Inc. are suing the company, saying they’ve been frozen out of board meetings and
blocked from getting information, reigniting a bitter power struggle within one of Canada’s wealthiest clans.

Melinda Rogers-Hixon says she’s the target of a “personal vendetta” by her older brother, Rogers Chair Edward Rogers, according to a letter contained in the
court filing. The Rogers siblings were close to an agreement that would have resolved their longstanding differences, but Edward Rogers reneged on it, according
to the Sept. 20 missive by Rogers-Hixon, which was sent to Chief Executive Officer Tony Staffieri.

The court petition was filed by Rogers-Hixon and her sister, Martha Rogers, and it argues the company has been “oppressive” to them.

The documents show that the fractures inside the prominent Toronto family have never healed.
</item 152>

<item 153>
Europe’s artists and labels could lose $137m annually to US recorded music rightsholders if EU law isn’t changed, trade groups warn (Music Business Worldwide,
2023-11-29T20:55:14+00:00)
What the failure of the “reciprocity” principle means in practice: US-based artists whose recordings are played on the radio in the EU will be able to collect
performance royalties, while EU artists will continue to get nothing from their recordings being played in the US.

Because royalties are paid from a collective pool of income, this will reduce payments to European artists by as much as 40% in some countries, the artists’
groups said, as that is the share of US music played on the radio in those countries.

IMPALA estimates that the annual loss to EU recorded music rightsholders as a result of “reciprocity” protections not applying in Europe would amount to
approximately €125 million (USD $137m) – money which would instead be handed to their US counterparts.
</item 153>

<item 154>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
HSF’s investments in seasonal Christmas ‘evergreens’ continue to pay off too, with cuts on Michael Buble’s Christmas album and – most famously – a share of
Mariah Carey’s perennial megahit, All I Want For Christmas Is You.

JKBX (pronounced "Jukebox") unlocks shared value from things people love by offering consumers access to music as an asset class — it calls them Royalty Shares.
In short: JKBX makes it possible for you to invest in music the same way you invest in stocks and other securities.Music Business Worldwide
</item 154>

<item 155>
OpenAI buffs safety team and gives board veto power on risky AI (TechCrunch, 2023-12-18T20:12:25+00:00)
OpenAI is expanding its internal safety processes to fend off the threat of harmful AI. A new “safety advisory group” will sit above the technical teams and
make recommendations to leadership, and the board has been granted veto power — of course, whether it will actually use it is another question entirely.

Normally the ins and outs of policies like these don’t necessitate coverage, as in practice they amount to a lot of closed-door meetings with obscure functions
and responsibility flows that outsiders will seldom be privy to. Though that’s likely also true in this case, the recent leadership fracas and evolving AI risk
discussion warrant taking a look at how the world’s leading AI development company is approaching safety considerations.

In a new document and blog post, OpenAI discusses their updated “Preparedness Framework,” which one imagines got a bit of a retool after November’s shake-up
that removed the board’s two most “decelerationist” members: Ilya Sutskever (still at the company in a somewhat changed role) and Helen Toner (totally gone).
</item 155>

<item 156>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Diversity is a superpower. It’s an ongoing process that I’ve put a lot of focus on, along with doing what I can to increase the number of women at our company.
There just aren’t enough of us, particularly within the most senior ranks at the labels.

UMG has [Nashville Chair & CEO] Cindy Mabe and me running standalone label groups, and I know that Lucian agrees with me that there needs to be more.

I will continue to do what I can to increase representation at Capitol Music Group and within the music business at large.Music Business Worldwide
</item 156>

<item 157>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
Not to mention this line in various HSF company reports to date: “The [HSF] Board is ultimately and solely responsible for overseeing the valuation of the
Company’s investments in music catalogues and has appointed [Citrin Cooperman] to perform this specialist work.”

WHAT’S really going on?

It’s a fair bet that Hipgnosis Songs Fund’s board – which last week appointed activist investor Christopher Mills as a non-exec Director – is making something
of a ‘hidden’ statement to shareholders with today’s announcement.

It may be a coded attempt by HSF’s board to gnash teeth towards HSM/Mercuriadis’ ‘call option’ – which, as MBW has pointed out before, leaves the exec with the
exclusive power to sweep in and acquire HSF’s portfolio under several different circumstances.
</item 157>

<item 158>
Europe’s artists and labels could lose $137m annually to US recorded music rightsholders if EU law isn’t changed, trade groups warn (Music Business Worldwide,
2023-11-29T20:55:14+00:00)
“We are seeing a clear and substantial drop in the revenue going to Dutch and other European performers and producers.” Will Maas, Ntb/Kunstenbond

“We call on the EU to act and also exert increased trade pressure on the USA to raise their level of [copyright] protection. Their stance is costing the world
music economy hundreds of millions a year.”

In the Netherlands, the first EU country to stop applying the reciprocity principle, “we are seeing a clear and substantial drop in the revenue going to Dutch
and other European performers and producers,” said Will Maas, chairman of the Dutch musicians’ union Ntb/Kunstenbond.

“This is what awaits other countries if nothing is done to address this.”
</item 158>

<item 159>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
Japanese prime minister Fumio Kishida will appear this week at a series of events aimed at attracting foreign investment © AFP via Getty Images

There are distinctive catalysts for that, he adds — noting a recent push by the Tokyo Stock Exchange for companies to improve their capital efficiency, and the
high profile decision of Warren Buffett to invest heavily in five of Japan’s largest trading houses.

Hitchens says: “Is there some healthy scepticism? Yes. However, global investment firms know that they need to invest and build their offerings in Japan to meet
the growing appetite, and that they need to pay attention to an equity market at a 33-year high.”

Topix, Japan’s main stock index, has risen more than 25 per cent this year, outperforming almost all the world’s developed market indices and, as some
conference attendees admit, creating a “fear of missing out” on a rally that may have significantly further to go.
</item 159>

<item 160>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
ChatGPT-maker Open AI said Friday it has pushed out its co-founder and CEO Sam Altman after a review found he was “not consistently candid in his
communications” with the board of directors.

“The board no longer has confidence in his ability to continue leading OpenAI,” the artificial intelligence company said in a statement.

In the year since Altman catapulted ChatGPT to global fame, he has become Silicon Valley’s sought-after voice on the promise and potential dangers of artificial
intelligence and his sudden and mostly unexplained exit brought uncertainty to the industry’s future.

Mira Murati, OpenAI’s chief technology officer, will take over as interim CEO effective immediately, the company said, while it searches for a permanent
replacement.

The announcement also said another OpenAI co-founder and top executive, Greg Brockman, the board’s chairman, would step down from that role but remain at the
company, where he serves as president.
</item 160>

<item 161>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Partners of CMG have made their own headlines in the past 12 months, too: Quality Control – which inked that JV with Motown back in 2015 – was sold to the
Scooter Braun-led HYBE America for $300 million in February; Elliot Grainge’s 10K Projects – with whom CMG partners for Ice Spice – was 51%-acquired by Warner
Music Group in September.

(CMG continues to work exclusively with Quality Control on acts such as Quavo, Lil Yachty and Lil Baby, while Ice Spice was ‘carved out’ of 10K’s Warner deal
and remains signed in partnership with CMG on an ongoing basis.)
</item 161>

<item 162>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
The present Board of Trustees of the Fund which consists of the Secretary of Education as Chairman with the Director-General of the National Economic and
Development Authority, the three Presidents of the Association of Christian Schools, Colleges and Universities (ACSCU), the Catholic Educational Association of
the Philippines (CEAP) and the Philippine Association of Colleges and Universities (PACU) shall also constitute the proposed Board of Trustees of the PhilEd.

The management team of PEAC will be the incoming management team of PhilEd.

Interestingly, PhilHealth, in addition to premiums collected from members as well as subsidies from local governments who have enrolled indigents in the
program, receives a share of the “sin taxes” collected from Tobacco and Sugar Sweetened Beverage. The justification for this is that tobacco smokers and sugar
sweetened beverage drinkers impose an additional burden on the healthcare system of the Filipinos and so must contribute to their health services. In Fiscal
Year 2022, this amounted to P74 billion.
</item 162>

<item 163>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
[EVP of Capitol Music Group] Orlando Wharton relaunched Priority Records and signed Kodak Black; [Motown SVP of A&R] Kenoe Jordan has been working closely with
YoungBoy NBA; and Gordan Dillard brought management and artist development experience from his role at SALXCO.

We also promoted Black executives from within, particularly in the areas of A&R and marketing. We’re still searching for the right leader for Motown, and won’t
stop until we find one befitting the stature and legacy of such an important label.

Ultimately, we don’t separate music based on genre at CMG, but we do have a number of labels – Blue Note, Motown, Priority, Astralwerks, Capitol Christian and
Tamla – so artists have real options here.

Music is music, and genres shouldn’t be defined by color.
</item 163>

<item 164>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
[Motown was spun out in early 2021, then returned to CMG in early 2023].

Second, we took a hard look at every aspect of our business. We revamped our entire organizational structure, reset our value system, and even replaced certain
terminology that was outdated. All to meet the needs of the modern music business. Arjun was key to this process; his expertise really drove a new dynamic in
how marketing, creative, international, digital and commerce now interact.

“Today, literally every plan is tailored for a specific artist or project — not pulled from a well-worn playbook — and our focus is on finding and creating
opportunities that will have an impact, no matter where an artist is in their development.”
</item 164>

<item 165>
Power struggle in one of Canada’s wealthiest clans has sister accusing chairman brother of ‘vendetta’ (Fortune, 2023-10-12T22:22:46+00:00)
Loretta Rogers — the mother of Martha, Melinda, Edward and Lisa Rogers — died in June 2022. Alan Horn and Phil Lind, two longtime executives who were on the
Rogers board and aligned with Edward Rogers, died this year.

— With assistance by Kevin Orland
</item 165>

<item 166>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
From a music industry perspective, Si No Estás is especially interesting because it provided Believe, the Paris-headquartered indie biz giant, with its
first-ever chart-topper on Spotify’s Global Top 50.

Iñigo Quintero – who last week released his follow-up track. Lo Que Queda de Mí – was signed to Believe in March via indie label/aggregator Acqustic.

The act’s worldwide success is just part of the story of Believe’s steady growth in Latin music in the past few years, which has been led by Alejandra Olea, the
company’s Managing Director, Americas.

Here, as part of our World Leaders series, Olea discusses the Iñigo Quintero story – including TikTok’s vital role in the explosion of Si No Estás.
</item 166>

<item 167>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
WHAT’S HAPPENED?

MBW Explains is a series of analytical features in which we explore the context behind major music industry talking points – and suggest what might happen next.
MBW Explains is supported by JKBX , a technology platform that offers consumers access to music royalties as an asset class.

The drama at Hipgnosis Songs Fund isn’t letting up for the Holidays, it seems.

This morning (December 19), the company’s board – now led by Chairman, Rob Naylor – issued a statement announcing that HSF would no longer, as previously
expected, be issuing its latest financial results today.

Instead, the results (covering the six months to end of September 2023) are now expected to be published sometime before the close of December 31.

The reason for the delay?
</item 167>

<item 168>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Call it our biggest, our best, our strongest—they’re all accurate.”

You referred to CMG not being in strong shape and going through turbulence when I took over, and that’s all true.

I don’t think any label group has been able to turn things around as quickly as my team and I have done in less than two years.

One decision that I’m guessing wasn’t in your control in the past few years was the ‘spinning out’ of Caroline/Virgin Music into what is now Virgin Music Group.
What have been the pros and cons of that move for you?

Virgin [first, Caroline] was a major priority for us since the launch of Capitol Music Group in 2012. We really prioritized this area, and oversaw the
transition from Caroline into Virgin directly within our company.
</item 168>

<item 169>
‘AfroFuture’s vision is to bring African art, cuisine, fashion, and music to a global audience.’ (Music Business Worldwide, 2023-10-30T20:29:31+00:00)
With discipline and a solid foundation around you, you can reach your desired level of success – even when you meet adversity or when doors continue to close –
you must never give up.

Trailblazers is supported by TuneCore. TuneCore provides self-releasing artists with technology and services across distribution, publishing administration, and
a range of promotional services. TuneCore is part of Believe.Music Business Worldwide
</item 169>

<item 170>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
In a rather damning note issued today covering the delay in the publication of HSF’s results, Brown wrote: “This is an early blow to the credibility of the new
[Hipgnosis Songs Fund] Board, and casts further doubt over the credibility of the independent valuer, Citrin Cooperman.”

Brown added that he was “surprised” to see that a second valuation expert had not been drafted in to value the HSF portfolio for the latest interim results,
especially as Kroll was appointed to consider the “reasonableness” of Citrin Cooperman’s assumptions for HSF’s previous set of results (to end of March 2023).

Added Brown: “We think the easiest solution now for the [HSF] Board is to apply an additional discount rate to the [Citrin Cooperman] valuation to reflect
current market uncertainty, on the basis that it is probably too late to employ another valuer.”
</item 170>

<item 171>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Accept and continue The BBC is not responsible for the content of external sites. End of instagram post by cadaea

But not everyone is positive.

Once upon a time, Activision games Crash Bandicoot and Spyro the Dragon were PlayStation exclusives, and some fans don't want to see a permanent switch to
Microsoft somewhere down the line.

It's even led some fans to make petitions calling for Microsoft to keep the games playable on all consoles in perpetuity.

What does it mean for the UK?

Activision Blizzard alone has studios in London, Guildford and Warrington. The business also owns King, the Stockholm and London-based makers of Candy Crush
Saga.

Image source, Getty Images Image caption, Activision Blizzard itself owns many developers, including the maker of Candy Crush Saga

Altogether this deal means more UK studios coming under the control of Microsoft.

Ukie, the body that represents games companies, told the BBC that this kind of international investment was "a crucial part" of the UK industry.
</item 171>

<item 172>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
He was recruited in 2014 to take lead of the startup incubator YCombinator.

“Sam is one of the smartest people I know, and understands startups better than perhaps anyone I know, including myself,” read YCombinator co-founder Paul
Graham’s 2014 announcement that Altman would become its president. Graham said at the time that Altman was “one of those rare people who manage to be both
fearsomely effective and yet fundamentally benevolent.”

OpenAI started out as a nonprofit when it launched with financial backing from Tesla CEO Elon Musk and others. Its stated aims were to “advance digital
intelligence in the way that is most likely to benefit humanity as a whole, unconstrained by a need to generate financial return.”

That changed in 2018 when it incorporated a for-profit business Open AI LP, and shifted nearly all its staff into the business, not long after releasing its
first generation of the GPT large language model for mimicking human writing.
</item 172>

<item 173>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
To this end, the first goal of the PDP is social transformation which includes, among others, sustained expenditure on social services, mainly education,
health, and social protection.

The first two goals of the PDP help attain the developmental objectives of efficiency and equity, which rest on the pillars of sustainability and resilience.
The third fosters societal resilience: an enabling environment encompassing institutions, macroeconomic stability, and the physical and natural environment.

Institutions are vital to economic acceleration, which is why the government’s steps to enhance the ease of doing business are most welcome. Infrastructure
development also enables an economy to sustain higher levels of growth, which, in turn, catalyzes yet more investment. The Public-Private Partnership (PPP) Act
is up for the signature of President Marcos and, if approved, is expected to further enhance the business atmosphere in mobilizing private resources for
infrastructure development.

The government aims to sustain its infrastructure program at 5-6% of GDP through 2028 amid a six-year medium-term fiscal framework.
</item 173>

<item 174>
Sony Music has issued nearly 10,000 deepfake takedowns… and other things we learned from Dennis Kooker’s speech about AI (Music Business Worldwide,
2023-11-30T21:28:03+00:00)
(In our report, MBW suggested that YouTube parent Google‘s recent submission to The United States Copyright Office (USCO) – in response to a request for written
submissions as part of a study around copyright law and policy issues raised by AI systems – may have influenced Sony’s absence from Dream Track.)

Google was just one of various tech giants and AI companies that submitted responses to the USCO, amongst them, Anthropic and Stability AI.

Anthropic, in its submission to the USCO, also argued that training (large language models) LLM’s on copyrighted material is fair use.

Stability AI made a similar argument. Its position on the issue of “Fair Use” concerning AI and copyrighted content resulted in the resignation of prominent
generative AI executive Ed Newton-Rex from the company.

As reported by MBW last week, Universal Music Group submitted its response to the USCO.
</item 174>

<item 175>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
Even so: one wonders if some new changes at HSF, announced today, are related to this ‘continuation vote’ – and whether or not they amount to concessions to
help keep HSF investors happy and confident in the firm’s long-term prospects… and voting ‘yes, let’s keep going’.

The shareholder frustration: NAV vs. public market

First, a bit of important context.

The fundamental revenue performance of HSF doesn’t seem to be under scrutiny from shareholders: the company posted its best-ever revenues in the 12 months to
end of March, while streaming ‘pro-forma’ revenue was up 14.8% YoY in calendar 2022.

Where HSF shareholders – as well as its management – are finding frustration is in the current gulf between the firm’s ‘operative Net Asset Value’ (‘operative
NAV’) and its value on the public market (i.e. its share price).
</item 175>

<item 176>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
the multiples that Merck Mercuriadis paid to acquire it?

Such questions will only be answered when Hipgnosis Songs Fund’s board elects to release the company’s six-monthly financial results to end of September 30.

The most important KPI within those results, in MBW’s view: the company’s Pro-Forma Revenue, and how it compares, like-for-like, vs. the previous year’s
equivalent period.

In the meantime, back in the ‘real world’ of the music biz, HSF is actually enjoying quite a fanciable Q4.

The company is benefitting from its cuts on hit albums including Taylor Swift’s 1989 (Taylor’s Version), via its acquired Jack Antonoff catalog, as well as
Swift’s Lover (via its acquired Joel Little catalog).
</item 176>

<item 177>
RA set to announce local as high-performance director – and how it could help land Schmidt as Wallabies coach (The Roar | Sports Writers Blog,
2023-12-11T22:30:02+00:00)
Rugby Australia is moving closer to naming their new director of high-performance, with World Rugby’s director of high-performance Peter Horne set to take on
the role – and the move could help land highly-regarded coach Joe Schmidt for the vacant Wallabies job.

As The Roar reported last week, Horne had emerged as the leading candidate in recent weeks.

It’s believed he has edged out former Sydney University, Australian Sevens and Harlequins’ director of rugby Billy Millard for the role.

Facebook Twitter Whatsapp Reddit Email Share

The finer points of the negotiations are being out, but it’s likely Horne will be announced over the next week once the sports administrator wraps up a crucial
series of meetings this week with World Rugby.

Horne is leading World Rugby meetings with tier-two nations this week in Sydney, with former Fiji coach Simon Raiwalui in attendance before he officially wraps
up and joins World Rugby.
</item 177>

<item 178>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
These amendments would give HSM a 12-month notice period as HSF’s investment advisor should the IAA be terminated at any point following the upcoming 2023
‘continuation vote’.

Another clause in the new IAA: If HSF’s share price stands at an average discount to ‘operative NAV’ of 10% or more across the month of January 2025 (with that
NAV determined at the time of publication of HSF’s interim report for the period to September 30, 2024), the HSF board says it intends to serve notice to
terminate the IAA with HSM.

However, HSF’s board has also given itself the freedom to un-terminate the IAA during the entire notice period that would follow (e.g. if HSF’s board serves
12-month notice on HSM at the end of January 2025, it would have until the end of January 2026 to withdraw its termination decision).
</item 178>

<item 179>
The inside story of Dave Clark's tumultuous last days at Flexport (Cnbc | World Business News Leader, 2023-10-02T17:46:00+00:00)
Five hours after the letter was sent, the source close to Petersen contacted CNBC and asked to retract their statements and all details related to Clark's
firing or about the so-called whistleblower. CNBC declined to retract his statements. Petersen has since deleted several of his posts criticizing Clark.

Dave Clark, Amazon's former senior vice president of worldwide operations. Lindsey Wasson | Reuters

The letter cited two documents that had been presented to the board. Both were viewed by CNBC. The first was a pre-acquisition financial analysis of the
Deliverr deal, and the second was a review of Flexport's first-quarter numbers. The Deliverr analysis was presented by the co-CEOs to the board for their
approval and was shaped by multiple prior board meetings. Clark's camp suggested that other factors may have led to the abrupt firing. For example, politics.
</item 179>

<item 180>
‘AfroFuture’s vision is to bring African art, cuisine, fashion, and music to a global audience.’ (Music Business Worldwide, 2023-10-30T20:29:31+00:00)
Trailblazers is an MBW interview series that turns the spotlight on music entrepreneurs with the potential to become the global business’s power players of
tomorrow. This time, we speak to Abdul Karim Abdullah, Co-Founder and CEO of Ghana-based cultural entertainment platform AfroFuture. Trailblazers is supported
by TuneCore.

The spotlight continues to shine on Africa’s music business.

Sub-Saharan Africa (SSA) was the world’s fastest-growing recorded music region in 2022, seeing 34.7% YoY growth (IFPI) last year, and the growth opportunity for
subscription music streaming in the SSA region is becoming significantly clearer.

Africa-focused music streaming service Mdundo, for example, recently reported a 239% YoY jump in revenue from paid subscriptions, with the company recording a
23.2% YoY increase in monthly active users (MAUs). Geographically, the streaming company’s focus is on five key SSA markets: Nigeria, Kenya, Tanzania, Ghana and
South Africa.
</item 180>

<item 181>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
The reason for the delay? According to UK-listed HSF, it’s all to do with a recently-updated company valuation from HSF’s official independent valuer,
US-headquartered Citrin Cooperman (CC).

The HSF board says this valuation from CC was “materially higher than the valuation implied by proposed and recent transactions in the sector”.

HSF’s board particularly points to two transactions/would-be transactions as evidence:

The proposed sale earlier this year of assets to Blackstone-backed Hipgnosis Songs Capital for USD $440 million (pre-costs) – or $417.5 million (post-costs) – a
proposal that was ultimately rejected by HSF shareholders; The sale of 20,000 “non-core” songs from HSF’s portfolio to an unnamed buyer (possibly Kobalt Music
Group) for $23.1 million, as announced on December 11.
</item 181>

<item 182>
Japan’s prime minister Kishida says: ‘reassess our economy’ (Financial Times, 2023-10-01T23:01:09+00:00)
“So people looking at the region are finding Japan incrementally more attractive. I’ve never seen such a consensus around what needs to be done for Japanese
companies to improve capital efficiency and returns on capital,” he adds.

Efforts by Japanese businesses to demonstrate better governance are aided by government initiatives to make Tokyo more attractive for foreign asset managers.
Kishida has promised major reform of the country’s $5tn asset management industry, which would ease regulations that had made it difficult for foreign and new
players to enter.

The government plans to expand the Nippon Individual Savings Account (Nisa) tax-free investment scheme from next year in a bid to unlock $14tn in household
financial assets that has long sat in cash and bank deposits.

“This is completely different from before,” says Stefanie Drews, president of Nikko Asset Management. “In the past, allocation to Japan had been tactical but
this time it is strategic and that is why it is much more meaningful.”
</item 182>

<item 183>
OpenAI's ex-chairman accuses board of going rogue in firing Altman: 'Sam and I are shocked and saddened by what the board did' (Fortune,
2023-11-18T15:33:09+00:00)
He’s sat with multiple heads of state to discuss AI’s potential and perils. Just Thursday, he took part in a CEO summit at the Asia-Pacific Economic Cooperation
conference in San Francisco, where OpenAI is based.

He predicted AI will prove to be “the greatest leap forward of any of the big technological revolutions we’ve had so far.” He also acknowledged the need for
guardrails, calling attention to the existential dangers future AI could pose.

Some computer scientists have criticized that focus on far-off risks as distracting from the real-world limitations and harms of current AI products. The U.S.
Federal Trade Commission has launched an investigation into whether OpenAI violated consumer protection laws by scraping public data and publishing false
information through its chatbot.
</item 183>

<item 184>
A deficit budget for 2024 (Business World, 2023-10-08T16:02:10+00:00)
told members of the US-ASEAN Business Council who visited Malacañang (ABS-CBN, Aug. 9, 2023).

Whom are we to believe, but inflation — which independently says it as it is.

“While inflation in the Philippines has been on a downward trend since January, the country needs to achieve a 3.7% average inflation rate for the next five
months for the country to hit the BSP’s forecast of 5.5% inflation for 2023, Assistant National Statistician Rachel Lacsa said (Ibid.). Some economists say that
deficit budgets and the remedies — monetary (borrowings increasing money supply) and fiscal (like raising taxes) increase inflation, and stubborn inflation
further entrenches structural deficits in the system. It is a vicious cycle.”

National budgets might not be innocent of political agendas (call them plans and programs) that can divert money from the proper socio-economic goals of
equilibrium as a balanced budget might work towards.
</item 184>

<item 185>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
That potential transaction is being managed for both HSF and HSC by two separate teams within their mutual investment advisor, Hipgnosis Song Management (HSM),
which is run and part-owned by Merck Mercuriadis.

When it announced its intention to explore the $440 million catalog sale to HSC two weeks ago, Hipgnosis Songs Fund confirmed that one of its motivating factors
was that the transaction could potentially act “as a catalyst for a re-rating of [HSF’s] share price”.

Aka: Increasing that share price to bring it up closer to the current operative NAV of the company.

HSC’s $440 million offer to acquire the 29 catalogs, HSF confirmed earlier this month, equates to a 26% increase on the amount HSF paid for those catalogs to
acquire them in the past.
</item 185>

<item 186>
‘Latin artists have been paving the way for deals that offer more control, transparency, and better economics.’ (Music Business Worldwide,
2023-12-07T20:32:11+00:00)
How did it end up distributed by Believe via Acqustic?

Believe’s strength is our presence across 50 countries around the world. By deploying local teams on the ground, we are fully part of the local music scenes,
and are able to identify the labels and artists with the most potential. So locally, our team’s role is to select local artists and labels to partner with and
accompany them in their development.

We are very selective on our approach as our goal is to provide them, regardless of their level of development, with the highest level of quality of service in
the market. In the case of Iñigo, we identified Acqustic as a promising new label in 2020, with a great team, a strong A&R vision and great track record. In
March 2023, they signed Iñigo and now Si No Estás is the smashing success we know.
</item 186>

<item 187>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
In the meantime, music emerged out of [digitization] better and stronger and more resilient. So, I would imagine the same will happen here, which is we’ll
likely be first.”

Asked when that sea change will occur, Kyncl said: “I would say within the next year you will see lots of evolution around AI… What you will likely see is
increasing quality at a very fast pace.”

Kyncl drew an analogy between the explosion of AI use among members of the public and the explosion of user-generated content (UGC) a decade or two ago. Just as
user-generated content often infringed on copyright, so too does AI threaten the rights of artists and music rights holders.

“I would say within the next year you will see lots of evolution around AI… What you will likely see is increasing quality at a very fast pace.”
</item 187>

<item 188>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Today, literally every plan at CMG is tailored for a specific artist or project — not pulled from a well-worn playbook — and our focus is on finding and
creating opportunities that will have an impact, no matter where an artist is in their development. The artist’s vision still lies at the heart of every plan,
but we really listen to the audience, which is smarter and savvier than ever, to determine if our marketing direction is working and if our artists are properly
engaged with their audience.

We strive to be ideas-driven and have honest constructive conversations with our artists and each other. We run our business efficiently, and are constantly
thinking about where we find real value for our artists.

Were there any other things at the top of your ‘to-do’ list?

Prioritization.
</item 188>

<item 189>
Hipgnosis Songs Fund Chair, Andrew Sutch, to step down; all-important ‘continuation vote’ likely to take place on October 26 (Music Business Worldwide,
2023-09-28T23:36:54+00:00)
HSF also confirmed a number of other new measures in a ‘circular’ to its shareholders today.

These measures included the fact that, if Hipgnosis Songs Fund shareholders vote to remain a publicly-traded fund (via that 2023 ‘continuation vote’) at the
firm’s next AGM, then another ‘continuation vote’ will be put in front of HSF shareholders at an Extraordinary General Meeting in January 2026.

(The ‘continuation vote’ that will take place in Q4 2023 has been scheduled ever since HSF went public in 2018 – i.e. five years after it floated. The 2026
‘Continuation Vote’, as newly-agreed, means another one is now being scheduled for around two years’ time.)

In addition, HSF today confirmed some new amendments to its ‘Investment Advisory Agreement’ (IAA) with HSM.
</item 189>

<item 190>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Elsewhere, Jubelirer’s team has secured Toosii’s biggest record to date with the 3X platinum Favorite Song, plus one of the US’s biggest-selling hip-hop debuts
of the year with Offset’s Set It Off.

In addition, long-term CMG signings such as Troye Sivan (recently Grammy nomm’d for his Rush video), Niall Horan, Fletcher, and Maggie Rogers have each
celebrated some of the biggest successes of their careers to date.

Discussing Capitol’s long-term investment into these acts, Jubelirer notes: “All are amazing songwriters and performers who are successful globally and have
built extremely passionate fan bases. Our focus continues to be on building a rich world for their superfans.
</item 190>

<item 191>
Strategizing for sustainable development (Business World, 2023-11-05T11:26:10+00:00)
Inflation is partly driven by supply-side issues and the government is allocating more resources to the agriculture sector to boost production. Mr. Marcos also
mentioned that the National Government had distributed 28,000 new tools and machinery to farmers. An additional 600 km of farm-to-market roads were laid down to
support the 14 million hectares of farmland, enhancing farmer access to markets. In addition, he signed Executive Order No. 28 in May, forming the Inter-Agency
Committee on Inflation and Market Outlook, which is tasked to keep inflation within government targets and boost the economy.

ENHANCING CLIMATE RESILIENCE

While price stability and fiscal sustainability are important macroeconomic issues, environmental sustainability is increasingly gaining importance. Climate
change uncertainties and challenges need to be managed and both the Philippine government and the private sector are hard-pressed to deliver their commitments
to addressing them. Despite climate change risks, the Philippines has the opportunity to position itself as a prime destination of foreign investments against
climate change or environmental, social, and governance (ESG) investments.
</item 191>

<item 192>
Michelle Jubelirer on Ice Spice, The Beatles, and reinventing Capitol Music Group: ‘I don’t think any label group has been able to turn things around as quickly
as my team and I have done in less than two years.’ (Music Business Worldwide, 2023-12-07T20:57:51+00:00)
Other priorities at Capitol over the past 12 months have included Tampa-born rapper/singer Doechii, signed to CMG via a JV partnership with Top Dawg and TDE at
the start of Jubelirer’s reign as Chair/CEO of CMG.

Doechii’s What It Is (Block Boy) is closing in on becoming the artist’s first Platinum record in the States; earlier this week, it was named TikTok’s fourth
biggest global track of 2023. (A debut Doechii album is anticipated in 2024; other new-act priorities at CMG next year include Young Miko and Rylo Rodriguez.)
</item 192>

<item 193>
From FAPE/PEAC to PhilEd (Business World, 2023-11-12T16:04:21+00:00)
We recently presented a paper at the 5th Paderanga-Varela Memorial Lecture entitled “Alternate Service Delivery Systems: Health and Education.” In that lecture,
we looked at the Department of Health (DoH) and the Department of Education (DepEd) as service delivery systems, delivering healthcare and education
respectively.

We concluded that the service delivery system of the DoH is far superior to the DepEd for two main reasons. The first is that the DoH has devolved its hospitals
to the local government units while the DepEd has not. Secondly, the DoH has spun off its health financing into the Philippine Health Insurance Corp.
(PhilHealth) while the DepEd has not. In this article we argue for the creation of the Philippine Education Development Fund (PhilEd).

When Isidro Consunji, President of DMCI Holdings, Inc. was asked by his officers what the role of his Chief Financial Officer (CFO) would be, he gave a
three-word answer, “Fund my dreams.”
</item 193>

<item 194>
OpenAI buffs safety team and gives board veto power on risky AI (TechCrunch, 2023-12-18T20:12:25+00:00)
Of course, the result of said drama was the sidelining of two of the more critical voices and the appointment of some money-minded guys (Bret Taylor and Larry
Summers), who are sharp but not AI experts by a long shot.

If a panel of experts makes a recommendation, and the CEO makes decisions based on that information, will this friendly board really feel empowered to
contradict them and hit the brakes? And if they do, will we hear about it? Transparency is not really addressed outside a promise that OpenAI will solicit
audits from independent third parties.

Say a model is developed that warrants a “critical” risk category. OpenAI hasn’t been shy about tooting its horn about this kind of thing in the past — talking
about how wildly powerful their models are, to the point where they decline to release them, is great advertising. But do we have any kind of guarantee this
will happen, if the risks are so real and OpenAI is so concerned about them? Maybe it’s a bad idea. But either way it isn’t really mentioned.
</item 194>

<item 195>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
Especially when SME has shown its own willingness to experiment with generative AI music platforms this week via this announcement about a project with David
Gilmour, The Orb, and AI company Vermillio?

Sources close to Sony Music’s HQ in New York have suggested to MBW that the company is taking an “artist-led” approach to its experiments with any AI platform
that can manipulate the work (or voice) of its roster.

In the case of YouTube’s ‘Dream Track‘, MBW understands, SME first offered the opportunity to participate to a number of its artists, but this group of acts did
not show enthusiasm about participating.

(If one of these artists was Bad Bunny, signed to Sony’s The Orchard, you can see why: The Puerto Rican superstar expressed fury the other week about a popular
track on TikTok that had cloned his vocal stylings via AI.)
</item 195>

<item 196>
Sony Music has issued nearly 10,000 deepfake takedowns… and other things we learned from Dennis Kooker’s speech about AI (Music Business Worldwide,
2023-11-30T21:28:03+00:00)
“If established early on, they will result in an even playing field for all participants so there will not be an unfair competitive advantage for a few at the
expense of future innovators.

“The principles will ensure that intellectual property businesses can succeed in this new world alongside tech partners, further advancing investment and
expanding economic opportunities. “Music Business Worldwide
</item 196>

<item 197>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
Worth remembering: The HSF board has known about Citrin Cooperman’s latest valuation (as of September 30) for at least the past eight days.

We know this because, as mentioned, on December 11, HSF announced that the $23.1 million price of an agreed HSF ‘non-core’ asset sale represented a 14.2%
discount vs. Citrin Cooperman’s latest valuation of the portfolio (i.e. the HSF board had seen this latest valuation).

Yet it took until today (December 19) for HSF to alert its investors to its dissatisfaction with this valuation.

WHAT does JP Morgan make of it all?

One of the closest watchers of Hipgnosis Songs Fund in recent years has been JP Morgan and its analyst Christopher Brown.
</item 197>

<item 198>
Hipgnosis Songs Fund’s board is concerned over Citrin Cooperman’s latest valuation of the company. What’s it going to do about it? (Music Business Worldwide,
2023-12-19T23:02:01+00:00)
Brown noted that a 0.5% rise in Citrin Cooperman’s discount rate (i.e. raising it from 8.5% to 9.0%) would “reduce the fair value of the [HSF] portfolio by
7.9%, which on a leveraged basis is [approximately a] 10% reduction in NAV [Net Asset Value]”.

Should HSF’s board go down this route, he noted, he expected “the [HSF] shares to weaken… given that this represents another ‘unforced error’”.

“This is an early blow to the credibility of the new [Hipgnosis Songs Fund] Board, and casts further doubt over the credibility of the independent valuer,
Citrin Cooperman.”
</item 198>

<item 199>
Keep Labs’ smart storage redefines medication management (TechCrunch, 2023-10-04T19:24:25+00:00)
He brought on Jeff Wandzura to lead the company.

Wandzura is a trained pharmacist who previously sold two digital health companies. Wilkins said he felt Wandzura’s skills were complementary to his skill set,
and it was the right thing to do for the company. “Honestly, it’s one of the best decisions I’ve made throughout my career as Jeff grounded the company, has
driven our enterprise success, and become a close friend.”

“As you can imagine, the pandemic brought about a lot of uncertainty, and we lost some good people,” Wandzura told me. “After I started speaking to preorder
customers to understand why they bought Keep, it was clear that I needed a partner from the pharma/pharmacy world.

“The world of medication compliance is complex, and we needed the clinical knowledge on the team. I wasn’t comfortable. And two, I’ve always felt a strong
fiduciary duty to my investors to make decisions in the company’s best interest, which meant checking my ego at the door.”

Wilkins continues to talk to customers.
</item 199>

<item 200>
Power struggle in one of Canada’s wealthiest clans has sister accusing chairman brother of ‘vendetta’ (Fortune, 2023-10-12T22:22:46+00:00)
Rogers’ corporate governance committee is conducting an investigation of the events that took place in 2021, documents show. The committee has asked for copies
of “all correspondence” between Rogers-Hixon and former CEO Natale, three other former executives, the five ousted directors, Martha Rogers, journalists and
others, according to a letter to Rogers-Hixon that’s included with the court filing.

“The investigation is intended to inform decisions that may be made about your status as a director of RCI,” says the letter signed by Robert Gemmell, a former
Citigroup Inc. banker who is Rogers’ lead director.

Although the company is controlled by a family trust, it’s structured in a way that gives significant power to the trust’s chair, in this case Edward Rogers,
the only son of late founder Ted Rogers. That’s what allowed him to reshape the board in 2021 over the opposition of family members.

The family dynamics have grown even more complicated in recent months because of the deaths of three key insiders.
</item 200>
=== END ITEM id=fa30a3881afc34d2 ===
