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

This file has 2 items.

=== ITEM id=b614e3bc41fa79c3 ===
Gold sentences and facts:
Sentence 0: Alternatively, you could buy a gift card to a store like GameStop (Amazon, GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.
  Fact 0.0: You could buy a gift card to a store like GameStop.
  Fact 0.1: Amazon and GameStop are examples of stores that sell gift cards.
  Fact 0.2: A GameStop gift card is useful if you don't know which console your giftee prefers.
  Fact 0.3: A GameStop gift card is useful if you want to give the giftee the option of buying accessories and games.
Sentence 1: Luckily, we’ve got six recommendations, ranging from modern Nintendo classics (that you can’t play on any non-Nintendo console) to indie games that are perfect for the Switch.
  Fact 1.0: The article has six recommendations.
  Fact 1.1: The recommendations range from modern Nintendo classics that you can't play on any non-Nintendo console.
  Fact 1.2: The recommendations include indie games that are perfect for the Switch.

Retrieved items:
<item 1>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
It was really and truly difficult to narrow it down to just six — there’s so much great stuff out there! — so if you’re looking for more recommendations,
definitely check out the 22 best Nintendo Switch games, 36 best couch co-op games for Nintendo Switch, and the best Nintendo Switch games for grown-ups.

The best classic Nintendo Switch games to play first

Nintendo is home to some of the most iconic gaming franchises, and a great place to start for any first time Switch owner is with these modern-day Zelda, Mario,
and Animal Crossing games. While it’s hard to pick just a handful from this wealth of options — not to mention other iconic Nintendo series — we’ve narrowed it
down to some of the platform’s absolute best.

The Legend of Zelda: Breath of the Wild

There are two standout Zelda games for the Switch that have gained the status of modern classic: Breath of the Wild and the sequel that came out this year, The
Legend of Zelda: Tears of the Kingdom.
</item 1>

<item 2>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 2>

<item 3>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Poetry for Neanderthals Good game is good. Fun time be had by all. Me think you enjoy. That may sound like word crimes, but it’s the gist of playing Poetry for
Neanderthals. Up to six players are tasked with getting their team to guess a word or phrase using only single-syllable words. And if you don’t, be prepared to
get whacked with an inflatable club.

Price: $19.99 Amazon Walmart Target

Disney Illusion Island (Nintendo Switch) Disney Illusion Island is a terrific intro to 2D side-scrolling “Metroidvania”-style games for kids. The art style is
cute and fun, you can play with up to three others in co-op mode, and if anyone is ever struggling and gets dangerously low on health, you can give them an
in-game hug to restore their vitality.
</item 3>

<item 4>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
Many games are huge. Others are endless. Some are so exciting that they swallow our news feeds whole. That’s where Polygon’s What to Play comes in: We curate
the best, most innovative, and most intriguing games on every platform, so you can spend less time searching, and more time playing.

eCongrats, you are the owner of a Nintendo Switch! It’s a wonderful position to be in, as the console has a robust, delightful library of games. Plus you not
only get to play them on a television screen or monitor; you can also take the console with you wherever you need to go. And it doesn’t hurt that there are tons
of cute Joy-Con colors, a great pro controller, and lots of themed peripherals for fans of all stripes.

The hardest part is where to even start, in terms of sorting through your options. Luckily, we’ve got six recommendations, ranging from modern Nintendo classics
(that you can’t play on any non-Nintendo console) to indie games that are perfect for the Switch.
</item 4>

<item 5>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 5>

<item 6>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
—Mike Mahardy

How the Polygon top 50 list works

Over the past few weeks, the Polygon staff voted, championed, debated, and ultimately threw up its hands and marveled at the list of mammoths, curiosities,
puzzle boxes, and black holes that is our top 50 games of 2023. Any video games that were released in 2023, received substantial updates in 2023, or achieved
renewed cultural relevance in 2023 were eligible for this list. Last year, the cutoff for consideration was Nov. 30. (You’ll notice a certain Firaxis Games
joint fairly high up our list.) This year, the cutoff was the same. Should we be thoroughly enamored with Warhammer 40,000: Rogue Trader or Avatar: Frontiers of
Pandora, we’ll make sure they’re considered for next year’s top 50.

Top 50

50. Mr. Sun’s Hatbox

Developer: Kenny Sun

Where to play: Nintendo Switch and Windows PC

Mr.
</item 6>

<item 7>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is currently available via gift card at Amazon and
Walmart for $71.89 ($8 off).

. In addition to offering all the same benefits as the Switch Online membership, it also grants access to Game Boy Advance, Sega Genesis, and Nintendo 64 games,
as well as DLC content for some titles. Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is
currently available via gift card at Amazon and Walmart for $71.89 ($8 off). Alternatively, you could buy a gift card to a store like GameStop (Amazon,
GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.

Gifts for the adventurers and globe-trotters

Is your giftee in dire need of a screen break?
</item 7>

<item 8>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Nintendo Switch lovers, meanwhile, might enjoy an annual subscription to Nintendo Switch Online , which starts at $19.99 a year (Amazon, Best Buy, and
GameStop). The membership lets giftees play with more than 70 retro games released during the NES, SNES, and original Game Boy eras. They can also play online
with friends and access cloud saves.

, which starts at $19.99 a year (Amazon, Best Buy, and GameStop). The membership lets giftees play with more than 70 retro games released during the NES, SNES,
and original Game Boy eras. They can also play online with friends and access cloud saves. If you’re willing to fork out extra money, you can also buy an annual
Nintendo Switch Online + Expansion Pack subscription . In addition to offering all the same benefits as the Switch Online membership, it also grants access to
Game Boy Advance, Sega Genesis, and Nintendo 64 games, as well as DLC content for some titles.
</item 8>

<item 9>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
Many games are huge. Others are endless. Some are so exciting that they swallow our news feeds whole. That’s where Polygon’s What to Play comes in: We curate
the best, most innovative, and most intriguing games on every platform, so you can spend less time searching, and more time playing.

There’s a lot to love about the Nintendo Switch, not least of which is the abundance of titles with local multiplayer features, making it a great console for
game night with friends or a casual play session with a roommate. We’ve collected some of our favorite titles that allow for good old-fashioned local play.

It’s also my preferred play style, as the last few years have given me more excuses to stay in and try new games. Local multiplayer makes ass-kicking games much
more approachable, thanks to friends respawning my character. I also love building something together in real time, like a farm in Stardew Valley, or causing
communal chaos like with Untitled Goose Game’s treacherous honking.
</item 9>

<item 10>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $119.99 Amazon Best Buy

8BitDo SN30 Pro (Special Edition) The 8BitDo SN30 is more than a small controller best suited for tiny hands. It also oozes nostalgic vibes to make you feel a
bit of what mom and dad did while playing the original SNES — albeit, with modern games on PC or the Nintendo Switch. What’s more, its see-through color schemes
are sure to entice just about everyone, regardless of what year you were born.

Price: $44.99+ Amazon Walmart 8BitDo

Nintendo Switch Lite (Isabelle’s Aloha Edition) The Steam Deck may have ushered in a new era of handheld gaming, but it’s a bit pricey and overbearing for a
child. That said, there’s still no substitute for the simplicity of Nintendo’s Switch Lite and its travel-friendly 5.5-inch display.
</item 10>
=== END ITEM id=b614e3bc41fa79c3 ===

=== ITEM id=ae3820407da6f1ad ===
Gold sentences and facts:
Sentence 0: One thing that might differentiate European AI startups from AI giants like OpenAI and Anthropic is that they’re thinking about regulation and compliance from day one.
  Fact 0.0: European AI startups may be differentiated from AI giants like OpenAI and Anthropic
  Fact 0.1: European AI startups are thinking about regulation and compliance from day one
Sentence 1: For example the GDPR and other requirements, there are no derogation from that in my proposal,” she said.
  Fact 1.0: The speaker gave the GDPR and other requirements as an example
  Fact 1.1: There is no derogation from the GDPR and other requirements in the speaker's proposal
  Fact 1.2: The speaker said this

Retrieved items:
<item 1>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
However, as Mistral is currently still in an R&D and pre-training phase for their models, she said they would be excluded from even the low tier compliance
requirements.

This report was updated to include the response from the French digital ministry; link to the Council’s PR; and with additional details from the presser —
including remarks about how the law might apply to Mistral. We also added details on civil society’s response
</item 1>

<item 2>
California’s privacy watchdog eyes AI rules with opt-out and access rights (TechCrunch, 2023-11-27T17:30:24+00:00)
Again, the GDPR provides a broadly similar right — stipulating that data subjects must be provided with “meaningful information about the logic involved” in
automated decisions that have a significant/legal effect on them. But it’s still falling to European courts to interpret where the line lies when it comes to
how much (or how specific the) information algorithmic platforms must hand over in response to these GDPR subject access requests (see, for example, litigation
against Uber in the Netherlands where a number of drivers have been trying to get details of systems involved in flagging accounts for potential fraud).

The CCPA looks to be trying to pre-empt attempts by ADMT companies to evade the transparency intent of providing consumers with access rights — by setting out,
in greater detail, what information they must provide in response to these requests. And while the draft framework does include some exemptions to access
rights, just three are proposed: Security, fraud prevention and safety — so, again, this looks like an attempt to limit excuses and (consequently) expand
algorithmic accountability.
</item 2>

<item 3>
There’s something going on with AI startups in France (TechCrunch, 2023-11-09T14:51:44+00:00)
Dust, a company that is working on integrating large language models with internal corporate data from GitHub, Notion or Slack, also took the stage for a demo
last night. At Dust’s office warming party, I realized that Dust shares its beautiful office building with Nabla, another French AI startup focused on helping
doctors leverage large language models and co-founded by former FAIR engineers. This proves once again that an AI ecosystem is emerging.

The founders of Mistral AI and Dust had to leave the meetup quickly after their demos as they were both invited for dinner at the Elysée Palace, the residence
of Emmanuel Macron. So there’s also some public support for AI startups in France. An entrepreneur recently told me that multiple AI startups are working
together on public tenders for government grants worth millions of euros as part of France 2030.

One thing that might differentiate European AI startups from AI giants like OpenAI and Anthropic is that they’re thinking about regulation and compliance from
day one.
</item 3>

<item 4>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
“It is a full package. It is a complete deal. And this is why we spent so much time,” he intoned. “This is balancing user safety, innovation for startups, while
also respecting… our fundamental rights and our European values.”

Clear road ahead?

Despite the EU very visibly patting itself on the back tonight on securing a deal on ‘world-first’ AI rules, it’s not quite yet the end of the road for the
bloc’s lawmaking process as there are still some formal steps to go — not least the final text will face votes in the parliament and the Council to adopt it.
But given how much division and disagreement there has been over how (or even whether) to regulate AI the biggest obstacles have been dismantled with this
political deal and the path to passing the EU AI Act in the coming months looks clear.

The Commission is certainly projecting confidence.
</item 4>

<item 5>
EU says incoming rules for general purpose AIs can evolve over time (TechCrunch, 2023-12-11T17:57:55+00:00)
“We have identified an important role for a scientific panel to be set up where the scientific panel can effectively help the Artificial Intelligence Office in
understanding whether there are new risks that have not been yet identified,” the official noted. “And, for example, also flag some alerts about the models that
are not captured by the FLOP threshold that for certain reasons could actually give rise to important risks that governments should should look at.”

While the EU’s executive seems keen to ensure key details of the incoming law are put out there in spite of there being no final text yet — because work to
consolidate what was agreed by co-legislators during the marathon 38 hour talks that ended on Friday night is the next task facing the bloc over the coming
weeks — there could still be some devils lurking in that detail. So it will be worth scrutinizing the text that emerges, likely in January or February.
</item 5>

<item 6>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
First, the application must address a real enterprise pain point prioritized by executives. Second, to provide tangible benefits and long-term differentiation,
the application should be composed of cutting-edge models that fit the specific and unique needs of the software. It’s not enough to simply plug into OpenAI;
rather, applications should choose their models intentionally while balancing cost, compute, and performance.

Third, the application is only as sophisticated as the data that it is fed. Proprietary data is necessary for specific and relevant insights and to ensure
others cannot replicate the final product. To this end, in-house middle-layer capabilities provide a competitive edge while harnessing the power of foundational
models. Finally, due to the inevitable margin of error of generative AI, the niche market must tolerate imprecision, which is inherently found in subjective and
ambiguous content, like sales or marketing.

How much technical competence can startups presume that their future enterprise AI customers will have in-house, and how much does that presumed expertise guide
startup product selection and go-to-market motion?
</item 6>

<item 7>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
We need robust tools and platforms to enable broader utilization among businesses and individuals. Startups have the opportunity here to act quickly, find novel
solutions to emerging problems, and define new categories.

Interestingly, even large tech companies recognize the gaps in their services and have begun investing heavily in startups alongside VCs. These companies apply
AI to their internal processes and thus see the value startups bring to LLM deployment and integration. Consider the recent investments from Microsoft, Nvidia,
and Salesforce into companies like Inflection AI and Cohere.

What can be done to ensure industry-specific startups that tune generative AI models for a specific niche will prove defensible?

To ensure industry-specific startups will prove defensible in the rising climate of AI integration, startups must prioritize collecting proprietary data,
integrating a sophisticated application layer and assuring output accuracy.

We have established a framework to assess the defensibility of application layers of AI companies. First, the application must address a real enterprise pain
point prioritized by executives.
</item 7>

<item 8>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
The Council’s PR further stipulates that the higher sanction (7%) would apply for violations of the banned AI applications, while penalties of 1.5% would be
levied for the supply of incorrect information. Additionally, it says sanctions of 3% could be imposed for violations of other AI Act obligations but also notes
that the provisional agreement allows for “more proportionate caps” on administrative fines for SMEs and start-ups in case of infringements. So there looks to
be some scope for AI startups to face smaller penalties for infringements than AI giants may invite.

The deal agreed today also allows for a phased entry into force after the law is adopted — with six months allowed until rules on prohibited use cases kick in;
12 months for transparency and governance requirements; and 24 months for all other requirements. So the full force of the EU’s AI Act may not be felt until
2026.
</item 8>

<item 9>
There’s something going on with AI startups in France (TechCrunch, 2023-11-09T14:51:44+00:00)
An interesting French AI startup in this field is Giskard, which is developing an open source testing framework, or “the best LLM antivirus in the market,” as
Giskard co-founder and CEO Alex Combessie told me. I’ll have more to write about Giskard in the coming days.

And another wave of stealth AI startups

Earlier this week, The Information reported that Adaptive, an AI startup based in Amsterdam and co-founded by French AI researcher Julien Launay, was about to
raise a seed around at a $100 million valuation. Adaptive helps companies iterate on their AI applications without relying on external data or annotations.

A source confirmed that Index Ventures is leading the Adaptive round, with Iconiq and Motier Ventures participating.

Another source told me that Index Ventures is also leading a seed round for an AI startup with a team split between Paris and London.
</item 9>

<item 10>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
That in and of itself is probably still largely unexplored territory that will see a lot of change and maturing in the next few years. One key aspect there
might be cost monitoring as well since companies like OpenAI charge largely “by the token,” which is a very different metric than most cloud computing.

What can be done to ensure industry-specific startups that tune generative AI models for a specific niche will prove defensible?
</item 10>

<item 11>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
“MEPs also insisted that, until harmonised EU standards are published, GPAIs with systemic risk may rely on codes of practice to comply with the regulation.”

The Commission has been working with industry on a stop-gap AI Pact for some months — and it confirmed today this is intended to plug the practice gap until the
AI Act comes into force.

While foundational models/GPAIs that have been commercialized face regulation under the Act, R&D is not intended to be in scope of the law — and fully open
sourced models will have lighter regulatory requirements than closed source, per today’s pronouncements.

The package agreed also promotes regulatory sandboxes and real-world-testing being established by national authorities to support startups and SMEs to develop
and train AIs before placement on the market.

Penalties and entry into force

Penalties for non-compliance can lead to fines ranging from €35 million or 7% of global turnover to €7.5 million or 1.5 % of turnover, depending on the
infringement and size of the company, per the parliament.
</item 11>

<item 12>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
Do you expect startups to build striated solutions for individual layers of the LLM stack, or pursue a more vertical approach?

While there are startups specializing in parts of the stack (like Pinecone), Valor’s focus is on applied AI, which we define as AI that is solving a customer
problem. Saile.ai is a good example — it uses AI to generate closeable leads for the Fortune 500. Or Funding U using its own trained dataset to create a more
useful credit risk score. Or Allelica, using AI on treatment solutions applied to individual DNA to find the best medical treatment for you personally in a
given situation.

Companies like Datadog are building products to support the expanding AI market, including releasing an LLM observability tool. Will efforts like what Datadog
has built (and similar output from large/incumbent tech powers) curtail the market area where startups can build and compete?

Tools like Datadog can only help the acceptance of AI tools if they succeed in monitoring AI performance bottlenecks.
</item 12>

<item 13>
Deepfake election risks trigger EU call for more generative AI safeguards (TechCrunch, 2023-09-26T17:26:57+00:00)
And also today, as we reported earlier, Jourova drew attention to early analysis conducted by some of the remaining signatories which she said had found X
performed the worst for disinformation ratios.

This suggests that X, which back in April was designated by the EU as a VLOP under the DSA, continues to put itself squarely in the Commission’s crosshairs —
including over its priority issue of tackling Kremlin propaganda.

As well as devising the anti-disinformation Code, the bloc’s executive is now responsible for oversight of VLOPs’ compliance with the DSA — with powers under
the new law to fine violators up to 6% of global annual turnover.
</item 13>

<item 14>
Deepfake election risks trigger EU call for more generative AI safeguards (TechCrunch, 2023-09-26T17:26:57+00:00)
“In this context, 832 videos related to the war have been fact-checked, of which 211 have been removed,” Jourova noted.

The EU also flagged reporting by Microsoft that told it Bing Search had either promoted information or downgraded questionable information in relation to almost
800,000 search queries related to the Ukraine crisis.

Jourova’s speech also highlighted a couple of other areas where she urged Code signatories to go further — calling (yet again) for more consistent moderation
and investment in fact-checking, especially in smaller Member States and languages.

She also criticized platforms over access to data, saying they must step up efforts to make sure researchers are empowered to scrutinize disinformation flows
“and contribute to the necessary transparency”.

Both are areas where X/Twitter under new owner, Elon Musk, has moved out of step with EU expectations on countering disinformation.

Twitter (now X) was an original signatory to the disinformation Code but Musk took the platform out of the initiative back in May, as critical scrutiny of his
actions dialled up in the EU.
</item 14>

<item 15>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
The Commission is certainly projecting confidence. Per Breton, work to implement the agreement starts immediately with the set up of an AI Office within the
EU’s executive — which will have the job of coordinating with the Member State oversight bodies that will need to enforce the rules on AI firms; and overseeing
the most advanced AI models, including by contributing to fostering standards and testing practices. A scientific panel of independent experts will be appointed
to advise the AI Office about GPAI models. “We will welcome new colleagues… a lot of them,” said Breton. “We will work — starting tomorrow — to get ready.”

Opposition to the inclusion in the AI package of tiered rules for general purpose AIs has been led, in recent weeks, by France — and French AI startup Mistral,
which had been lobbying for a total carve out from obligations for foundational models/GPAIs. In the event the deal agreed by the Spanish presidency does
contain some obligations for GPAIs and foundation models. So it’s not the total carve out Mistral and its lobbyists have been pushing for.
</item 15>

<item 16>
California’s privacy watchdog eyes AI rules with opt-out and access rights (TechCrunch, 2023-11-27T17:30:24+00:00)
The current draft further stipulates that behavioral advertising use-cases cannot make use of a number of exemptions to the opt-out right that may apply in
other scenarios (such as if ADMT is being used for security or fraud prevention purposes, for example).

The CPPA’s approach to regulating ADMT is risk-based, per Soltani. This echoes another piece of in-train EU legislation: the AI Act — a dedicated risk-based
framework for regulating applications of artificial intelligence which has been on the table in draft form since 2021 but is now at a delicate stage of
co-legislation, with the bloc’s lawmakers clashing over the not-so-tiny-detail of how (or even whether) to regulate Big AI, among several other policy disputes
on the file.

Given the discord around the EU’s AI Act, as well as the ongoing failure of US lawmakers to pass a comprehensive federal privacy law — since there’s only so
much presidential Executive Orders can do — there’s a plausible prospect of California ending up as one of the top global rulemakers on AI.
</item 16>

<item 17>
8 predictions for AI in 2024 (TechCrunch, 2023-12-19T16:19:34+00:00)
But while a few egregious examples of misuse will be punished, a lack of relevant laws specific to it means that it will necessarily only haphazardly be brought
to court. On that note…

Early adopters take new rules by the horns

Big moves like the EU’s AI Act could change how the industry works, but they tend to be slow to take effect. That’s by design, so companies don’t have to adjust
to new rules overnight, but it also means that we won’t see the effect of these big laws for a good while except among those willing to make changes
preemptively and voluntarily. There will be a lot of “we are beginning the process of…” talk. (Also expect a few quiet lawsuits challenging various parts of
laws.)

To that end we can expect a newly flourishing AI compliance industry as the billions going into the technology prompt matching investments (at a smaller scale,
but still considerable) in making sure the tools and processes meet international and local standards.
</item 17>

<item 18>
EU lawmakers bag late night deal on ‘global first’ AI rules (TechCrunch, 2023-12-09T02:28:09+00:00)
There was also agreement on a “two-tier” system of guardrails to be applied to “general” AI systems, such as the so-called foundational models underpinning the
viral boom in generative AI applications like ChatGPT.

As we reported earlier, the deal reached on foundational models/general purpose AIs (GPAIs) includes some transparency requirements for what co-legislators
referred to as “low tier” AIs — meaning model makers must draw up technical documentation and produce (and publish) detailed summaries about the content used
for training in order to support compliance with EU copyright law. For “high-impact” GPAIs (defined as the cumulative amount of compute used for their training
measured in floating point operations is greater than 10^25) with so-called “systemic risk” there are more stringent obligations.

“If these models meet certain criteria they will have to conduct model evaluations, assess and mitigate systemic risks, conduct adversarial testing, report to
the Commission on serious incidents, ensure cybersecurity and report on their energy efficiency,” the parliament wrote.
</item 18>

<item 19>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
You cannot escape conversations about AI no matter how far or fast you run. Hyperbole abounds around what current AI tech will be able to do (revolutionize
every industry!) and what current AI tech will be able to do (take over the world!). Closer to the ground, TechCrunch+ is working to understand where startups
might find footholds in the market by levering large language models (LLMs), a recent and impactful new method of creating artificially intelligent software.

How AI will play in startup land is not a new topic of conversation. A few years back, one venture firm asked how AI-focused startups would monetize and whether
they would suffer from impaired margins due to costs relating to running models on behalf of customers. That conversation died down, only to come roaring back
in recent quarters as it became clear that while LLM technology is quickly advancing, it’s hardly cheap to run in its present form.

But costs are only one area where we have unanswered questions.
</item 19>

<item 20>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
Incumbents like Datadog, New Relic and Splunk have all produced LLM observability tools and do appear to be putting a lot of R&D dollars behind this, which may
curtail the market area in the short-term.

However, as we have seen before with the inceptions of the internet and cloud computing, incumbents tend to innovate until innovation becomes stagnant. With AI
becoming a household name that finds use cases in every vertical, startups have the chance to come in with innovative solutions that disrupt and reimagine the
work of incumbents. It’s still too early to say with certainty who the winners will be, as every day reveals new gaps in existing AI frameworks. Therein lie
major opportunities for startups.

How much room in the market do the largest tech companies’ services leave for smaller companies and startups tooling for LLM deployment?
</item 20>
=== END ITEM id=ae3820407da6f1ad ===
