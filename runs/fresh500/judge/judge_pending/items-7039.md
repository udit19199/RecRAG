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

=== ITEM id=ec2bc6ec4465c827 ===
Gold sentences and facts:
Sentence 0: The innovative system has essentially allowed YouTube users to upload content without paying much attention to copyright, while ensuring that copyright owners are paid.
  Fact 0.0: The innovative system has essentially allowed YouTube users to upload content without paying much attention to copyright
  Fact 0.1: The innovative system ensures that copyright owners are paid
Sentence 1: “There are thousands of creators online that don’t make money on YouTube or other platforms.
  Fact 1.0: There are thousands of creators online who don't make money on YouTube
  Fact 1.1: There are thousands of creators online who don't make money on other platforms

Retrieved items:
<item 1>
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
</item 1>

<item 2>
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
</item 2>

<item 3>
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
</item 3>

<item 4>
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
</item 4>

<item 5>
Sony Music has issued nearly 10,000 deepfake takedowns… and other things we learned from Dennis Kooker’s speech about AI (Music Business Worldwide,
2023-11-30T21:28:03+00:00)
(In our report, MBW suggested that YouTube parent Google‘s recent submission to The United States Copyright Office (USCO) – in response to a request for written
submissions as part of a study around copyright law and policy issues raised by AI systems – may have influenced Sony’s absence from Dream Track.)

Google was just one of various tech giants and AI companies that submitted responses to the USCO, amongst them, Anthropic and Stability AI.

Anthropic, in its submission to the USCO, also argued that training (large language models) LLM’s on copyrighted material is fair use.

Stability AI made a similar argument. Its position on the issue of “Fair Use” concerning AI and copyrighted content resulted in the resignation of prominent
generative AI executive Ed Newton-Rex from the company.

As reported by MBW last week, Universal Music Group submitted its response to the USCO.
</item 5>

<item 6>
Can anyone survive Fortnite as a job? (Polygon, 2023-10-19T16:01:20+00:00)
Suddenly, “live service” was everywhere — and games like Overwatch, which couldn’t achieve a similar pace, were posed as disappointments by content creators.

Does an average player truly need their favorite game to give them something new, week in and week out? Developers say getting half of their players to actually
finish games is unusual and worth celebrating, because the reality is that most people will never finish a game they start. Twenty-two percent of purchased
games on Steam are unplayed outright. A number of things affect these percentages, like being a part of a sale or Game Pass, but the statistics still paint a
picture. A reported 25% of players between the ages of 18 and 34 enjoy games between three and six hours a week, 28% play two hours or less, and 19% play
between 13 to 24 hours or more, according to Statista. As they get older, fans apparently spend less time in games. In the most engaged age group, half of all
players only log a couple of hours or so per week in their favorite games.
</item 6>

<item 7>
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
</item 7>

<item 8>
French soccer players back African mobile video network StarNews Mobile in $3M round (TechCrunch, 2023-10-30T19:14:32+00:00)
Content creators often face challenges in generating revenue due to limitations on existing streaming platforms. As a result, StarNews connects them to mobile
users who often lack access to relevant content due to expensive mobile data plans and a shortage of services tailored to local markets. A win-win for both
parties.

“I realized that while I could monetize jokes and horoscopes via telcos for several years, no one was monetizing content on the traditional platforms,
especially in Africa,” said the ​​Los Angeles-based Cameroonian entrepreneur to TechCrunch. “There are thousands of creators online that don’t make money on
YouTube or other platforms. So it was just putting two and two together, saying, ‘Well, this content is here that no one knows about and is very difficult to
get the audience on YouTube and search, but I can help creators make money because I have a relationship with the telcos.’”

Mobile operators are pivotal in propelling content within Africa’s media industry, with unmatched distribution capabilities.
</item 8>

<item 9>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
To progress this ‘incubator’, YouTube said it was working behind the scenes with a number of UMG-affiliated artists;

and jointly announced that the video platform was launching an – a program by which new tools and innovations will be developed at YouTube in close conjunction
with artists and the music biz. To progress this ‘incubator’, YouTube said it was working behind the scenes with a number of UMG-affiliated artists; Also in
August, YouTube publicly committed to three principles/pledges behind its development of music-based generative AI tools . These pledges promised “appropriate
protections… for music partners who decide to participate” in said tools. They promised “invest[ment] in the AI-powered technology” that, amongst other things,
would help YouTube “protect our community of viewers, creators, artists and songwriters… [from] trademark and copyright abuse” .
</item 9>

<item 10>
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
</item 10>

<item 11>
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
</item 11>

<item 12>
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
</item 12>

<item 13>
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
</item 13>

<item 14>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
Sir Lucian Grainge, Chairman and CEO of Universal Music Group, said of UMG’s decision to offer a limited license to ‘Dream Track’: “We have a fundamental
responsibility to our artists to ensure the digital ecosystem evolves to protect them and their work against unauthorized exploitation, including by generative
AI platforms.

“At the same time, we must help artists achieve their greatest creative and commercial potential – in part by providing them access to the kind of opportunities
and cutting-edge creative tools made possible by AI.”

“We have a fundamental responsibility to our artists to ensure the digital ecosystem evolves to protect them and their work against unauthorized exploitation,
including by generative AI platforms.
</item 14>

<item 15>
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
</item 15>

<item 16>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
This all seemed to hint at a desire to build a ‘Content ID’-style system on YouTube to control and police content made by cloning artists’ voices;

publicly committed to three principles/pledges behind its development of music-based . These pledges promised in said tools. They promised that, amongst other
things, would help YouTube . This all seemed to hint at a desire to build a on YouTube to control and police content made by cloning artists’ voices; Then,
earlier this month, YouTube announced it was developing a specific system for music partners that allowed them to request the removal of content on its platform
that “mimics an artist’s unique singing or rapping voice”.

Evidently, all of this was enough for Universal Music Group and Warner Music Group to dip their toe into the ‘Dream Track’ experiment – though not without
caution.
</item 16>

<item 17>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
They’re stars, for sure. But in both the case of Universal Music Group and Warner Music Group, they’re – currently anyway – not the biggest megastars on either
company’s books.

You might not expect, at this early stage, for the likes of UMG to put forward Drake, Taylor Swift, or The Beatles – or for WMG to put forward Ed Sheeran or Dua
Lipa – to be guinea pigs in any early AI music experiments, even if they’re run by ‘friends’ of the music industry like YouTube.

You might, then, also understandably wonder if there have been significant licensing payments made by YouTube to UMG and WMG for the right to play with the AI
vocals of artists who have signed off on ‘Dream Track’ thus far. And, if so, if these payments are being placed against any as-yet-unrecouped advances that some
of these artists may have on their label accounts.
</item 17>

<item 18>
Warner Music Group boss Robert Kyncl on AI, why labels still exist, and 2 other things we learned from his Q&A at the Code Conference (Music Business Worldwide,
2023-09-28T23:37:22+00:00)
Robert Kyncl, Warner Music Group

In Kyncl’s view, the solutions put in place to address UGC form a “blueprint” than can be used to address AI-generated content on platforms as well.

“When YouTube was formed… people started to upload content, including copyrighted material, which, obviously, put YouTube into hot water with lots of different
copyright holders. And I had the privilege of working through a lot of that and fix it up.

“But we made we made a very important decision, which was to go above and beyond the law, and build a fingerprinting software that allowed us to track the
copyright on our platform, and then have commercial relationship[s] with copyright holders to send them the money. Out of that we built a multi-billion-dollar
business, which now is a multi-billion-dollar business per year. And it was an incredible new revenue stream for everyone. AI is that with new super tools.”
</item 18>

<item 19>
Sony Music’s artists aren’t involved in YouTube’s new voice-cloning AI experiment. Not unrelated: Google’s recent filing with the US Copyright Office. (Music
Business Worldwide, 2023-11-23T18:48:48+00:00)
More broadly, you might ponder a bigger question.

When the day comes that YouTube asks the world’s biggest superstars to wholeheartedly embrace ‘Dream Track’, will Google’s recent US Copyright Office filing
give said superstars – and their record companies – pause for thought?

JKBX (pronounced "Jukebox") unlocks shared value from things people love by offering consumers access to music as an asset class — it calls them Royalty Shares.
In short: JKBX makes it possible for you to invest in music the same way you invest in stocks and other securities.Music Business Worldwide
</item 19>

<item 20>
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
</item 20>
=== END ITEM id=ec2bc6ec4465c827 ===

=== ITEM id=034e92362f842c7c ===
Gold sentences and facts:
Sentence 0: The highly anticipated follow-up to 2018’s Spider-Man: Into the Spider-Verse sees Miles Morales facing off not only against a dimension-hopping nemesis in the form of the Spot, but a whole multiverse of Spider-Mans, Spider-People, and even a Spider-Dinosaur as he attempts to save the day once again.
  Fact 0.0: The follow-up to 2018's Spider-Man: Into the Spider-Verse is highly anticipated
  Fact 0.1: The follow-up sees Miles Morales facing off against a dimension-hopping nemesis in the form of the Spot
  Fact 0.2: The follow-up sees Miles Morales facing off against a whole multiverse of Spider-Mans, Spider-People, and even a Spider-Dinosaur
  Fact 0.3: Miles Morales is attempting to save the day once again
Sentence 1: Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
  Fact 1.0: Mainstream Spider-Man stories are increasingly Spider-Men stories
  Fact 1.1: Spider-Man 2 is the third Spidey game from Insomniac
  Fact 1.2: Spider-Man 2 is no different from mainstream Spider-Man stories

Retrieved items:
<item 1>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to break free of expectation and canon

Narratively, juggling two Spider-Mans requires a different kind of deftness. Two villains new to the series take center stage — Kraven the Hunter and Venom — as
well as a returning cast of nearly every villain from the previous two games. Without delving into spoilers, a large majority of that cast is sidelined early
on, leaving Kraven and Venom as our principal antagonists, albeit with large roles for returning villains the Lizard (who made a brief appearance in Miles
Morales) and Mister Negative. There are others besides them that should delight comic fans, setting up future conflicts for either expansions or the presumed
Spider-Man 3 to tackle. If what you come to Spider-Man for is spectacle and villainy, Spider-Man 2 has the goods and then some.

As for our heroes, Miles and Peter return from their individual outings for a dramatic team-up.
</item 1>

<item 2>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
MJ in Spider-Man 2 vs. MJ from Insomniac’s 2018 installment

While there are similarities between the character’s iterations in two titles, a lot of drastic differences are also present. Speaking of similar aspects, the
first game had a mission where Mary gets to use a taser to shock the guards. Well there’s no taser in Spider-Man 2, she’s got a stun gun now.

Then, there are moments of hiding and sneaking past the enemies. In the original game, there were missions like the one in Grand Central Station where MJ had to
stay hidden from a number of Mr. Negative’s demons to defuse a bomb. Similarly, in Spider-Man 2, MJ is seen hiding from the hunters during the ‘Wake Up’ quest.
But what’s actually changed?

Well, the very difference lies in the lack of MJ’s abilities in the first game and how she’s evolved in the second.
</item 2>

<item 3>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
One of the Miles-specific side quests involves learning about the artistic history of Harlem, and it entwines the real-life histories of Josephine Baker,
Langston Hughes, and Charlie Parker with the fictional history of SHIELD and other Marvel properties. An early mission shows off Insomniac’s technical chops
with a section that cleverly borrows a trick from Ratchet & Clank: Rift Apart. Of the two Spider-Mans, it’s Miles who feels more alive with the possibility to
break free of expectation and canon.

[Ed. note: Spoilers follow for Spider-Man: Across the Spider-Verse.]

The recent Spider-Man: Across the Spider-Verse has an obsession with “canon events,” pivotal moments in a Spider-Man’s life that the film’s villain, Spider-Man
2099, is dedicated to maintaining across the multiverse.
</item 3>

<item 4>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
There’s a visible growth in her arc especially considering her profession as a journalist. Yes, she’s Peter’s love interest, but that’s not everything she’s
there for. Players can easily see it happening throughout the game’s duration.

The verdict?

ADVERTISEMENT Article continues below this ad

It’s obvious to expect that a lot of fans who didn’t like MJ’s missions in the first installment won’t like her this time as well. But considering how she was
before and how she’s in Spider-Man 2, the overall change is quite praiseworthy. Things are different this time, thankfully.

MJ’s missions are now having some actual meaning attached to them rather than acting like fillers. Players who want to have a few interesting moments aside from
the main quests featuring Miles and Peter can have a sense of finishing well-designed stealth quests. Mary’s gameplay missions end up increasing the overall
quality of Spider-Man 2.
</item 4>

<item 5>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Whether it’s the upside-down kiss, the death of Uncle Ben or Jefferson Davis, or simply the spider bite that starts it all, Spider-Man 2099 believes that
upholding these canon events, even the painful ones, is key to preserving the stability of each strand of reality. Miles disagrees, believing it is Spider-Man’s
job to resist the seemingly inevitable — to always do what’s right, not simply what’s preordained. The film ends with a promise of pushing back against
Spider-Man 2099, and with it, the established canon.

I was hungry for Spider-Man 2 to push back in a similar way — to treat the established story like Angela Carter repurposing “Little Red Riding Hood” to her
whims, like Michael Cunningham plumbing “Rumpelstiltskin” for a story about the desire to have a child, or like Helen Oyeyemi and her body of work.
</item 5>

<item 6>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
The game also sheds its predecessor’s odious Spider-Cop bits in favor of establishing a deeper connection between the Spider-Mans and their city, giving the
game room to breathe while further immersing you in its heroes’ worlds and struggles.

And then there’s the gameplay. For my money, there are few experiences more enjoyable in gaming than swinging around New York City with Spider-Man. It was fun
in the early 2000s, and it’s still fun now. And with a bigger map to explore (and wings to fly, if you so choose to use them), there’s basically no limit to the
fun you can get up to. The deployment of two protagonists is seamless — Peter and Miles play differently, bringing their own stories and desires to the table —
and switching between them is effortless. It’s also the rare open-world game that doesn’t feel bloated with missions and side quests, instead leaving you
wanting more Spider adventures. —PV

7.
</item 6>

<item 7>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
One can even call her the third unofficial superhero in the latest PS5 exclusive.

A refreshing take on Mary Jane’s stealth missions makes her a strong character in Marvel’s Spider-Man 2

ADVERTISEMENT Article continues below this ad

In the first title, stepping into MJ’s shoes was a great concept, but the devs somehow couldn’t execute the plan flawlessly. As a result, missions featuring her
as a playable character were heavily criticized by most of the fans. There was nothing too special about those quests whatsoever.

Now, looking at Mary Jane in Marvel’s Spider-Man 2, there’s a very clear difference one can make out. In short, it feels comparing night and day. Being a
journalist at The Daily Bugle, her character is bound to go places in order to investigate mysteries. The first game had such situations, but the sequel
improved on them. It gives MJ a lot more strength instead of being someone who always needs to be rescued in the last moment. But how?
</item 7>

<item 8>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
There’s so much going on in this patter-filled, joke-a-second comedy that it feels like 2023’s Everything Everywhere All at Once, right down to the big life
messages smuggled into all the goofery. It’s a high-speed joke-fest that doesn’t take Barbie any more seriously than she deserves — but does pay solemn homage
to all the ways, positive and negative, that Barbie fandom makes people feel. —TR

8. Spider-Man: Across the Spider-Verse

Directors: Joaquim Dos Santos, Kemp Powers, Justin K. Thompson

Cast: Shameik Moore, Hailee Steinfeld, Daniel Kaluuya

Where to watch: Netflix, or for digital rental/purchase

2018’s Spider-Man: Into the Spider-Verse changed the game for superhero movies and animated movies. It raised the bar for what a Spider-Man story could be, and
inspired animators to push the boundaries of what their movies could look like.
</item 8>

<item 9>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
As for our heroes, Miles and Peter return from their individual outings for a dramatic team-up. Their two stories are threaded together, allowing for randomized
encounters where Peter might show up while you’re playing as Miles (or vice versa), with the two of you tag-teaming a random criminal and slamming them into the
ground in what feels like the world’s least fair fight. And yes, they do the Spider-Man-pointing-at-Spider-Man meme in-game. And yes, it is charming the first
time (though maybe less so the second). The main story sometimes swaps Spider-Mans mid-mission, as in the dramatic opening sequence where Sandman coats the city
in dust as Peter and Miles rush to help firefighters and first responders, with eerie echoes of 9/11. Side missions often allow either Spider-Man to tackle
them, but the main story beats require one or the other, as each hero is allowed his full particularity as a singular Spider-Man.
</item 9>

<item 10>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Peter’s plot involves a retelling of the Venom origin story, with beats that will be recognizable to those even passingly familiar with the Spider-Man mythos.
If Spider-Man 2 is a game of retellings, Peter’s story clings most closely to the canon. If you’ve seen Sam Raimi’s Spider-Man 3, you’ll know the gist of what
to expect when the symbiote finds its way to Peter. It isn’t until the late game that Peter’s story starts pushing more strongly against our canonical memories
and into something more unique to Insomniac.

Miles’ story takes more liberties. Hailey Cooper, Miles’ love interest from his solo game, returns here, taking more of an MJ-esque role and carving out her own
identity separate from Miles’. American Sign Language is featured heavily throughout Miles’ missions because of Hailey’s presence, feeling as natural and
integral to the story as anything from the canon.
</item 10>

<item 11>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
You play as both the yassified Peter Parker from Spider-Man Remastered and Miles Morales from his eponymous debut in 2020, switching between the two at your
leisure with all the speed afforded by the PlayStation 5’s SSD.

In fact, speed is one of the primary improvements on display in the first PS5-exclusive Spider-Man game. New to the series are web wings, which allow the
Spider-Mans to fly through the city, gliding over rooftops and gaining speed from wind tunnels without needing to rely on buildings, bridges, or other anchors
for web-slinging. (They’re especially useful when crossing the East River into the newly added Brooklyn and Queens.) Web-swinging is faster now as well,
enhancing that ineffable feeling of being Spider-Man as you glide through New York with ease. Whether you’re playing as Miles or Peter, traversing the three
available boroughs is an undeniable joy — so much so that I found myself using fast travel less frequently than in the previous two games, because movement felt
that much more fluid.
</item 11>

<item 12>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
The game’s narrative remains intact, no matter what. There never occurs a feeling of the devs trying too hard to make it seem like her missions are stretching
out of their boundaries.

Although they are designed well this time but one has to commend Insomniac’s team to keep a limit on not making MJ’s gameplay moments seem forced or going
beyond a certain point. They serve their purpose without affecting the main plot of Marvel’s Spider-Man 2 or overlapping with Peter or Miles’ stories. In a way,
each character has been given a good amount of time to shine. At times, it may feel like MJ’s playable sequences should have been extended. But it’s nice to see
that the devs decided to not do that; sometimes less is more and fine.

Despite Spider-Man 2 being more of a Peter’s story (in its entirety), MJ’s role has been given equal significance too. There’s a visible growth in her arc
especially considering her profession as a journalist.
</item 12>

<item 13>
The best movies of 2023 so far (Polygon, 2023-10-07T12:38:36+00:00)
Maybe Hollywood as a whole took away the wrong lesson (we’ve seen so many multiverse movies), but Into the Spider-Verse redefined genre staples.

The sequel continues to raise the bar. It’s a little busier than the first, pulling in more characters, more frantic visuals, more emotional throughlines, but
it’s still bold, daring, and unlike anything else in the superhero movie sphere.

As the characters bounce across the multiverse, the animation style shifts, with each character rooted in a different style. Spider-Gwen’s world is rendered
with watercolors, which shift according to the tone of her story. She gets a step up in this movie — a second chance for Gwen Stacy, whose previous iterations
across media have not ended well. Meanwhile, Spider-Punk, the brash counterculture rebel, is made up of collaged bits, and animated against the norm so he
stands out even more. Every frame of the movie is a visual feast, just bursting with lovingly rendered details.
</item 13>

<item 14>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
“Those slavering jaws; the lolling tongue; the rime of saliva on the grizzled chops.”

This is Angela Carter, not on Venom, but on the wolf from “Little Red Riding Hood” in The Bloody Chamber, her collection of reimagined folk and fairy tales.
It’s actually from “The Company of Wolves,” which is one of three retellings of “Little Red Riding Hood” in the collection, each with its own spin on the
familiar tale.

Polygon Recommends is our way of endorsing our favorite games, movies, TV shows, comics, tabletop books, and entertainment experiences. When we award the
Polygon Recommends badge, it’s because we believe the recipient is uniquely thought-provoking, entertaining, inventive, or fun — and worth fitting into your
schedule. If you want curated lists of our favorite media, check out What to Play and What to Watch .
</item 14>

<item 15>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Or, to give a more mass media example, like Star Wars: Visions, which gives creative leeway to a variety of animators and storytellers to play with the very
basics of what makes Star Wars Star Wars.

Spider-Man 2 doesn’t go quite this far, but where it does go is still satisfyingly slant. Wrinkles to critical characters and plot points will keep even
seasoned Spider-fans on their toes. Moreover, it plays like a dream, with smart additions to combat that enhance the power fantasy of being Spider-Man. Each
Spider-Man now has a full arsenal of special moves and gadgets that complement one another, making even the most basic combat encounter feel like a
choreographed ballet of kicks, thwips, and zaps. The game is beautifully rendered, taking full advantage of the newest PlayStation, with such detailed textures
on each unlockable suit that you’d swear they were real, and ray-traced window after ray-traced window in a loving rendition of New York.
</item 15>

<item 16>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
If you want curated lists of our favorite media, check out What to Play and What to Watch .

Retellings are compelling because they allow writers to toy with readers’ preconceived notions of how the story “should go,” both in terms of genre conventions
and in terms of plot. We know Little Red Riding Hood will go to her grandmother’s house, where she will find that her grandmother has been eaten by a wolf, just
as we know Spider-Man will be bitten by a radioactive spider. The fun, both for the author and the reader, comes in deviating from those norms — in finding new
ways to tell old tales.

With Marvel’s Spider-Man 2, Insomniac Games attempts something similar.

Mainstream Spider-Man stories are increasingly Spider-Men stories, and Spider-Man 2, the third Spidey game from Insomniac, is no different.
</item 16>

<item 17>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct. 20 on PlayStation 5. The game was reviewed using a pre-release download code provided by Sony Interactive
Entertainment. Vox Media has affiliate partnerships. These do not influence editorial content, though Vox Media may earn commissions for products purchased via
affiliate links. You can find additional information about Polygon’s ethics policy here .
</item 17>

<item 18>
Spider-Man: Across the Spider-Verse on Netflix, A Haunting in Venice, and every new movie to watch this weekend (Polygon, 2023-11-03T22:15:00+00:00)
Here’s everything new to watch this weekend!

New on Netflix

Spider-Man: Across the Spider-Verse

Where to watch: Available to stream on Netflix

Genre: Superhero action

Run time: 2h 20m

Director: Joaquim Dos Santos, Kemp Powers, Justin K. Thompson

Cast: Shameik Moore, Hailee Steinfeld, Oscar Isaac

The highly anticipated follow-up to 2018’s Spider-Man: Into the Spider-Verse sees Miles Morales facing off not only against a dimension-hopping nemesis in the
form of the Spot, but a whole multiverse of Spider-Mans, Spider-People, and even a Spider-Dinosaur as he attempts to save the day once again.

From our multiversal review:

Not every theme and plot and moment in Across the Spider-Verse lands, particularly with the other part of this story still most of a year away.
</item 18>

<item 19>
Spider-Man 2 toys with Marvel history to be as much fun as possible (Polygon, 2023-10-16T14:00:00+00:00)
(If you can get past the Frankenstein-ification of the boroughs, that is. RIP Chelsea.)

There are hints of greater thematic aspirations within Spider-Man 2. Questions about mass incarceration, recidivism, and reintegration into society for formerly
incarcerated people; worries about the surveillance state and what we give up when we engage with modern technology. These things appear, however fleetingly, in
Spider-Man 2, but there isn’t enough time to elaborate on any single one in the unrelenting march of set-piece after glorious set-piece.

But I’m glad they’re there, anyway. Because if we’re going to retell a story, we ought to retell it anew. Canons were made to be broken, and Spider-Man 2 swings
in that direction. With a sequel teed up by the game’s final act, I’m eager to see where Insomniac goes with that momentum. Next stop: the Bronx.

Marvel’s Spider-Man 2 will be released Oct.
</item 19>

<item 20>
Mary Jane in Marvel’s Spider-Man 2 Is a Disguised Superhero, in a Good Way (Essentially Sports, 2023-11-01T21:00:28+00:00)
With the recent release of Marvel’s Spider-Man 2, Insomniac has witnessed a huge appreciation from fans for delivering a memorable sequel. Not to mention the
epic portrayal of Peter Parker and Miles Morales fighting against some of the strongest villains. But then, there’s MJ as well who has made a comeback from the
first installment. And it’s her arc that has actually received an impressive elevation this time. Especially when considering the poorly received missions
featuring Mary Jane in the original game from 2018.

America’s Favorite Video Today

So what’s actually changed in 2023 that has created a vast difference? There are certain key reasons making Mary Jane in Spider-Man 2 a treat to watch. Not just
from the perspective of her relationship with Peter, but her own missions showcasing a different side this time. One can even call her the third unofficial
superhero in the latest PS5 exclusive.
</item 20>
=== END ITEM id=034e92362f842c7c ===

=== ITEM id=7638a36259232950 ===
Gold sentences and facts:
Sentence 0: As with most places in the UK, you’re more likely to see the lights between October and March.
  Fact 0.0: Most places in the UK are more likely to show the lights between October and March.
Sentence 1: Philip McErlean witnessed the aurora borealis shine above the southern shores of Lough Neagh, Northern Ireland.
  Fact 1.0: Philip McErlean witnessed the aurora borealis shine above the southern shores of Lough Neagh.
  Fact 1.1: Lough Neagh is in Northern Ireland.

Retrieved items:
<item 1>
Northern Lights: Here are the best tips to help you spot the stunning display in the US and abroad (FOX News - Lifestyle, 2023-10-08T08:30:36+00:00)
This winter, head north and bring your warm hat and mittens with you as you watch the stunning Northern Lights, or Aurora Borealis, vividly light up the sky.

The display is expected to be even stronger and brighter than it has been in the past because of the sun's recent activity.

"Recent observations of sunspots, a measure of how active the sun is, show a dramatic increase from this time last year, and we are approaching the expected
peak of the 11-year solar cycle in 2024 or 2025," New Scientist reported.

NORTHERN LIGHTS DAZZLE IN OVER HALF-DOZEN STATES: NEW YORK, MINNESOTA, ARKANSAS

"This means that over the next few months in the Northern Hemisphere, the Northern Lights will probably be stronger than they have been for at least a decade."
</item 1>

<item 2>
The best places to see the Northern Lights in the UK (The Independent - Travel, 2023-12-21T13:01:28+00:00)
Northumberland, England

The Northern Lights over Bamburgh’s lighthouse (Getty Images/iStockphoto)

Another International Dark Sky Park, Northumberland’s National Park reportedly boasts the darkest skies in the UK (so is also an excellent stargazing spot).
Although it sits at a more southerly latitude than many other light-spotting locations, the aurora has been seen over Hadrian’s Wall and Bamburgh in the past,
and the county itself remains one of the most reliable locations to see the display in England. Lights are only usually visible here after particularly strong
geomagnetic storms, so it may be an idea to keep track of these if planning a visit. Again, the areas near the coast – themselves in an Area of Outstanding
Natural Beauty – can be better for seeing the aurora due to the presence of fewer clouds.
</item 2>

<item 3>
The best places to see the Northern Lights in the UK (The Independent - Travel, 2023-12-21T13:01:28+00:00)
Fortunately for Brits, you don’t necessarily need to trek to these countries to see the aurora borealis; sightings have become more frequent in the UK, with the
lights seen as far south as Wiltshire in February 2023.

Although numerous UK locations have reported sightings in recent years, these do tend to be in northern areas of the British Isles. It’s tough to predict
exactly when and where the spectacle will make an appearance, but we’ve rounded up a list of the best places where you might be lucky enough to see the Northern
Lights in the UK.

Hebrides, Scotland

The Lights above Skye in the Inner Hebrides (Getty Images/iStockphoto)

This northern archipelago off the western Scottish coast comprises hundreds of islands, split into the Inner and Outer Hebrides. While the Lights can be seen in
Skye and other isles of the Inner Hebrides, your best bet for seeing the lights remains in the Outer Hebrides, likely on the islands of Lewis or Harris.
</item 3>

<item 4>
The best places to see the Northern Lights in the UK (The Independent - Travel, 2023-12-21T13:01:28+00:00)
This area is situated around the Glenlivet Estate, forming the Tomintoul and Glenlivet park. An area with “remarkably dark skies”, the region is busy all year
thanks to its vast amount of wilderness to explore and wildlife to see.

While mountains and hills may block views, there are plenty of dark areas that are perfect for seeing the lights between mid-October and mid-March (especially
those nearer the coast, where views are less likely to be interrupted by clouds).

Yorkshire Dales, England

The lack of light pollution makes the Yorkshire Dales a great place to spot the aurora (Getty Images/iStockphoto)

With a northerly, light-pollution free location as the gold standard for seeing the Northern Lights in the UK, the Yorkshire Dales are an oft-viable
destination.
</item 4>

<item 5>
The best places to see the Northern Lights in the UK (The Independent - Travel, 2023-12-21T13:01:28+00:00)
Over 100 miles from the mainland, the remote isle is home to plenty of tranquil countryside and coastal scenery, providing dozens of spots where you can
potentially watch the lights away from the light pollution of nearby settlements.

The season here runs from mid-October to mid-March, with winter again being the best time to try and see the phenomenon (there are less than six hours of
daylight during the shortest days). Though light shows aren’t guaranteed during your stay, wildlife spotting, walking and exploring the towns more than make up
for any disappointment should the aurora fail to materialise.

Read more on UK travel:

Cairngorms, Scotland

The Cairngorms are home to an area of International Dark Sky Park (Getty Images/iStockphoto)

The UK’s largest National Park is another Scottish destination for potentially seeing the Northern Lights. The park is home to Ben Nevis, the highest peak in
the UK, and one of the UK’s International Dark Sky Parks (areas noted for “possessing an exceptional or distinguished quality of starry nights”).
</item 5>

<item 6>
The best places to see the Northern Lights in the UK (The Independent - Travel, 2023-12-21T13:01:28+00:00)
Snowdonia, Wales

A strong storm made the Lights visible in Snowdonia in this photo (Getty Images/iStockphoto)

One of three Dark Sky reserves in Wales, Snowdonia also boasts the country’s highest peak, largest lake, its own section of mountain railway and 1,497 miles of
public footpaths. The 823-square mile park provides views of the Milky Way and major constellations on clear nights, with the odd shooting star to make up for
those nights where you miss out on an aurora borealis show. As with most places in the UK, you’re more likely to see the lights between October and March. For
the best views, head to the lakes of Llyn Geirionydd and Llyn y Dywarchen or to Ty Cipar, between Llan Ffestiniog and Ysbyty Ifan.
</item 6>

<item 7>
The best places to see the Northern Lights in the UK (The Independent - Travel, 2023-12-21T13:01:28+00:00)
Lake District, England

The clear skies over Buttermere in the Lake District (Getty Images/iStockphoto)

While better known as a destination for walking, hiking and simply enjoying the peace and tranquility of the surrounding nature, the Lake District is also one
of the best places in England to see the Northern Lights. The area is an exceptional place for stargazing too and is currently seeking to become an
International Dark Sky Reserve. Though the lights are rarer here than in Scotland, the lakeside backdrops make for particularly dramatic surroundings if the
lights do appear, with excellent view points at Grizedale Forest, Wasdale, the Langdale Valley and Derwentwater.

Read our reviews of the best UK hotels
</item 7>

<item 8>
The best places to see the Northern Lights in the UK (The Independent - Travel, 2023-12-21T13:01:28+00:00)
Sign up to Simon Calder’s free travel email for expert advice and money-saving discounts Get Simon Calder’s Travel email Please enter a valid email address
Please enter a valid email address SIGN UP I would like to be emailed about offers, events and updates from The Independent. Read our privacy notice Thanks for
signing up to the

Simon Calder’s Travel email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{
/verifyErrors }}

One of the world’s most spectacular natural phenomena, at certain periods during the year the Northern Lights regularly light up the skies of northern countries
that sit in the ‘aurora zone’ of the Arctic Circle.

The light show happens when electronically charged particles enter the Earth’s atmosphere from space, producing dazzling displays of green, yellow, purple and
even red lights.

This is visible every year in some areas of European countries like Finland, Iceland, Sweden and Norway, while there are regular sightings in parts of Canada
and Greenland too.
</item 8>

<item 9>
The best places to see the Northern Lights in the UK (The Independent - Travel, 2023-12-21T13:01:28+00:00)
The aurora was seen here as recently as April 2023; the park is one of England’s Dark Sky Reserves and the largest in the UK, and will be hosting a joint Dark
Skies Festival with the North York Moors National Park in February 2024. It has four Dark Sky Discovery sites (designated nationwide for “good sightlines of the
sky” and a lack of light pollution), which are in Buckden National Park Car Park, Tan Hill Inn and both Hawes and Malham National Park Visitor Centres.

According to the park’s website, on clear nights you can see as many as 2,000 stars, the Milky Way and even the International Space Station. The Perseid meteor
shower occurs in August, though the best time to see the Lights is still between September and March – just remember to wrap up warm and follow any aurora
updates online or on specially dedicated apps.
</item 9>

<item 10>
The best places to see the Northern Lights in the UK (The Independent - Travel, 2023-12-21T13:01:28+00:00)
The flat beaches and countryside are great viewing points, while the remote parts of the islands are subject to almost no light pollution. The exceptionally
dark skies here are known to be good for star gazing; even if you miss the lights, there’s every chance you’ll see the Orion Nebula, the Milky Way and the Great
Andromeda galaxy.

The ‘season’ here runs from September to April, though the aurora is most common in winter, when skies get dark in the late afternoon. In February, the Isle of
Lewis hosts its own Dark Skies Festival, with events including live music, film and theatre.

Shetland Isles, Scotland

The Shetland Isles are a good Scottish destination for light spotting (Getty Images/iStockphoto)

The most northerly point in all of Britain, Shetland lies closest to the North Pole and is a location where locals can expect to see the Northern Lights a few
times every winter.
</item 10>
=== END ITEM id=7638a36259232950 ===
