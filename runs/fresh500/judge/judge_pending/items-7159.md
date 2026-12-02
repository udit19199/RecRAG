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

=== ITEM id=b203667eb89ba494 ===
Gold sentences and facts:
Sentence 0: The world is watching the humanitarian crisis in Gaza unfold in real time through firsthand accounts documented on, of all places, Snapchat.
  Fact 0.0: The world is watching the humanitarian crisis in Gaza unfold in real time
  Fact 0.1: The world is watching through firsthand accounts
  Fact 0.2: The firsthand accounts are documented on Snapchat
  Fact 0.3: Snapchat is an unexpected place for these documentations
Sentence 1: As was said during the Covid pandemic, the state has to do whatever it takes to achieve these goals.
  Fact 1.0: It was said during the Covid pandemic that the state has to do whatever it takes to achieve these goals
  Fact 1.1: The state has to do whatever it takes to achieve these goals

Retrieved items:
<item 1>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Other countries and regions have reported similar declines in their private-market capital flows this year.

As the war enters its sixth day, many people are being called up to the reserves, or volunteering to help in other ways. With the tech industry skewing younger,
it’s estimated that anywhere between 10% and 30% of all of Israel’s tech employees are getting mobilized. More than 500 VCs have pledged their support of the
efforts, too.

“In the spirit of peace and unity, we encourage the global venture community to support and engage with Israeli startups, entrepreneurs, and investors as they
navigate through these challenging times,” the signatories wrote.

To better understand the on-the-ground situation for Israeli entrepreneurs, we spoke to a number of startup founders, PR people who work with startups and
investors. The predominant response was that the businesses have to continue to operate as best they can, to help ensure the economic viability of the country.
</item 1>

<item 2>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
The second objective, at the same time, is to exact an… pic.twitter.com/MzKs7tfv4M — Benjamin Netanyahu - בנימין נתניהו (@netanyahu) October 7, 2023

Reacting to this, however, a user said that knowing the proficiency of the Mossad he found the idea of a "surprise attack" to be a willing lie.

Well, you got the war you wanted Beni...at what cost of Israeli lives you don't care. Knowing the proficiency of the Mossad I find the idea of a "surprise
attack"to be a willing lie on your side of this. https://t.co/35qRvgBJt2 — timm (@timmainsson) October 7, 2023

Ben Muasya, a journalist, said that Mossad is overrated.
</item 2>

<item 3>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
Kopelman separately suggested in a tweet that Cosgrave is in the pocket of Doha and Qatar, a country that many believe is connected to the financing of Hamas.
That was enough to push Garry Tan, the head of Y Combinator, over the edge, too.

“I refuse to appear at Web Summit and am canceling my appearance,” he said. “I condemn Hamas and pray for peace for the Israeli and Palestinian people.”

We’ve reached out to Tan and Kopelman to ask if they are advising portfolio companies and partners at their firms against also attending. Tan declined to
comment, and Kopelman has yet to respond.

Web Summit has provided us with a statement on the cancellations, saying that the organization is talking to “a number of people about their attendance at Web
Summit” but is not in a position to discuss exacts and individuals.

“We understand that it is an incredibly sensitive and painful time during this utter tragedy of war. We want to reiterate our devastation for the loss of
innocent life in Israel and Gaza.
</item 3>

<item 4>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
"I was asked twice, in Ireland and by the Voice of America, why Hamas had been begging for five weeks to return hostages and we were only now bowing to US
pressure to take back our children. I was interviewed by Piers Morgan in London who is very confrontational, who spoke to me about pictures from Gaza and said
'this the most shocking thing I have ever seen.' And I told him Piers, 'the most shocking thing we have seen in our lives was the slaughter on October 7.' Then
he answered 'you are right.'"

From questions like these, do you get the feeling that everyone in the world hates us and they are all anti-Semites?

"It's not true that everyone hates us and they are all anti-Semites. We enjoy a great deal of support in the world. People understand that what happened on
October 7 crossed a line with atrocities that cannot be repeated and for which there can be no excuse.
</item 4>

<item 5>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
RELATED ARTICLES Tech experts battle to shut down Gaza financial pipeline

"Overnight, we started receiving hundreds of reports about unusual activity by customers of financial institutions in the State of Israel," she says. Before
October 7, IMPA received about 100 reports a day dealing with terror financing. That number jumped to about 1,000. "There is a 900% increase in reports on
terror financing, and we don't waste time, everything happens very, very quickly. As we receive the information, we simultaneously pass it on to the operational
professionals who locate the money pipelines, and block them. Some information will not necessarily lead to terror financing, but we don’t have time to waste.
Bank CEOs call and draw our attention to the information they convey to us that warrants special attention."

Has information from banks and financial institutions led to blocking the money pipeline for terrorism?

"There was very high-quality intelligence that we passed on to the security agencies. We don't always know the results."
</item 5>

<item 6>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
Users report that Instagram has flagged comments containing the emoji as “potentially offensive,” hiding the comment.

Meta initially did not respond to follow-up requests for comment. When asked for comment, Stone pointed TechCrunch to Meta’s updated newsroom post, which did
not directly address issues related to comments containing the Palestinian flag.

The organization has also received countless reports of Meta flagging and restricting Arabic content, even if it’s posted by news outlets. Jalal Abukhater,
7amleh’s advocacy manager, said that the organization has documented multiple cases of journalists on Instagram reporting the same news in Arabic, Hebrew and
English, but only getting flagged for their Arabic content.

“It’s literally journalistic content, but the same wording in Hebrew and English does not get restricted,” Abukhater said. “As if there’s better moderation for
those languages, and more careless moderation for Arabic content.”
</item 6>

<item 7>
After warning, the EU opens investigation into X over alleged disinformation (TechCrunch, 2023-10-13T00:38:56+00:00)
They must also clearly communicate their T&Cs to users and be able to demonstrate proper enforcement.

Larger platforms like X also have additional obligations to identify and mitigate systemic risks such as disinformation, gender-based violence or negative
effects on the exercise of fundamental rights.

Additionally, the regulation includes a “crisis response” mechanism (Article 36) which enables the Commission to adopt rapid-fire measures on larger platforms
in situations of “serious threat”, such as war.

Since Saturday’s attacks in Israel, posts identified as false have been spotted circulating on X — including, in one example, a clip that purported to show
Hamas missile attacks on Israel but was actually footage from a video game.

Meanwhile X’s ability to respond internally to reports of content problems have been drastically pared back after Musk’s takeover last year — which saw major
layoffs, including in content moderation and human rights as part of the new billionaire owner’s bid to improve the platform’s profitability.
</item 7>

<item 8>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Undoubtedly, those numbers are all going to be significantly lower this year, not least because the disruptions of this war are coming directly on the heels of
a major protest movement.

The tech industry led opposition to the government’s bid for judicial reform. Even before the fighting started, it was voting with its feet, and some companies
and investors are already refusing to do business in the country with the prospect of the reforms getting pushed through. (That effort, in turn, has been
brought to a halt: People on the two sides of that debate are now standing together for what they see as the significantly bigger fight and threat.)

Even before last weekend’s assault, startup investment in Israel was way down from the prior year. As TechCrunch’s Anna Heim reported in July, “With a
provisional tally of $3.2 billion for the first half of the year, funding activity in Israel dropped by 73% compared to the same period in 2022, IVC data
shows.” Other countries and regions have reported similar declines in their private-market capital flows this year.
</item 8>

<item 9>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
Following the mass shooting at a high school in Parkland, Florida in 2018, students used the map to document and archive the nationwide classroom walkout
demanding stricter gun control. During the Black Lives Matter protests in 2020, Snapchat users posted videos expressing solidarity and recording instances of
police violence against protestors.

This also isn’t the first time that Snap Map has been used to demonstrate the disparity between Israeli cities and occupied Palestinian territories. The May
2021 court ruling to evict Palestinian families from Sheikh Jarrah prompted weeks of protests internationally, and violent fighting between Hamas and Israel. On
Snapchat’s heat map, Stories posted throughout Israel showed users washing their cars and celebrating their birthdays. Stories posted from Gaza documented a
neighborhood reduced to rubble.

Snap Map is especially relevant as other mapping sites limit features in the region at the request of the Israel Defence Forces (IDF). Google disabled live
traffic conditions in Israel and the Gaza Strip for Google Maps and Waze last week, Bloomberg reports, “out of consideration for the safety of local
communities.”
</item 9>

<item 10>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
In an Instagram Story last year, supermodel and activist Bella Hadid, who is of Palestinian descent, alleged that Instagram “disabled” her from posting content
on her Story “pretty much only when it is Palestine based.” She said she gets “immediately shadowbanned” when she posts about Palestine, and her Story views
drop by “almost 1 million.”

As soon as Kehlani got super vocal and changed her profile picture to “i stand with Palestine” she got shadowbanned.

Just as they did to Bella Hadid. The propaganda is insane.

THEY TRY TO SILENCE US. DON’T STOP!!

FREE PALESTINE. 🇵🇸🇵🇸 pic.twitter.com/4lUvZsUbiA — Sabby Targaryen 🐉 (@whoisitbad) October 14, 2023

Meta blamed technical errors for the removal of posts about Palestine during the 2021 conflict.
</item 10>

<item 11>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
A number of videos posted to X since the attacks have been identified as entirely unrelated to the conflict — including footage that was filmed last month in
Egypt and even a clip from a video game that had been posted to the platform with a (false) claim it showed Hamas missile attacks on Israel.

A Wired report yesterday summed up the chaotic situation playing out on Musk’s platform in an article entitled “The Israel-Hamas War Is Drowning X in
Disinformation.”

At one point, Musk himself even recommended people follow accounts that had posted antisemitic comments and false information in the past — although he
subsequently deleted the tweet where he had made the suggestion.
</item 11>

<item 12>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
Everyone knows that even if they are not affiliated with Hamas, they are not free to present the full truth, because they are not allowed to. There is not a
single photo of a terrorist, there is not a single photo of a missile being launched from a densely populated area, from a mosque or a school, not even a single
photo from the Hamas tunnels under Shifa. Why? Because these reporters, even if they are not explicitly on the side of Hamas, operate under a dictatorial regime
and cannot provide the information even if they wanted to. And it is very important to continue reminding the world how much the information that reaches them
is biased and does not reflect reality."

Despite all this, Levy feels he must stress that not everyone is against us. "I don't want to give the impression that all the interviewers are hostile and
every question is delusional. Absolutely not. I have many interviews with reporters who understand what is happening here and simply want to get information and
hear the Israeli side, which is completely legitimate."
</item 12>

<item 13>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
Users can still use navigational features to get around, but aren’t able to see real-time traffic data, according to Bloomberg, because live updates could
reveal the Israeli military’s movements. The Hill reports that Apple Maps took similar action in compliance with the IDF’s request.

The company isn’t indifferent to geopolitical conflict, however. Last year, Snap disabled its heat map in Ukraine as a “safety precaution,” The Verge said, to
prevent Russia from tracking civilian evacuations. Instead, Snap displayed a “curated feed” of public Stories.

A spokesperson for Snap told TechCrunch that Snap Map will stay live to allow users to continue sharing their experiences during the crisis, and that the
company is monitoring hot spots for content that may spread misinformation or incite violence. Snap will “closely assess” if it needs to take additional action.

The spokesperson also acknowledged that Snap Map is a crucial resource for “authentic user-generated content” from perspectives that may not be reflected by
traditional news outlets.
</item 13>

<item 14>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
“This was also a global issue that was fixed within a few hours. We understand people rely on these tools and we’re sorry to anyone who felt the impact of these
issues,” the post stated.

It’s unclear if this “bug” impacted accounts posting content unrelated to Gaza. Instagram users have posted screenshots showing that Stories about Palestine
have received significantly fewer views than other Stories posted on the same day, and allege that their view counts went back up when they posted content
unrelated to the conflict.

ofc IG’s hiding my stories about Palestine, y’all see the difference? lmaoaoaoao pic.twitter.com/1iYIIKBhtN — ༒︎ (@arxbprince) October 15, 2023

A user based in Egypt, who asked to stay anonymous for fear of harassment, said her posts usually get around 300 views, but when she started posting
pro-Palestine content after the Hamas attack earlier this month, her stories would only get one to two views.
</item 14>

<item 15>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Solve something that could at first seem impossible, and you may be on the right path. If there isn’t a very real chance of failure, you’re doing it wrong.

On that lighthearted rant, here’s what’s been cookin’ in the world of startups at TechCrunch this week!

Someone call security

If you haven’t been paying attention to what our cybersecurity team has been covering, you have been missing out. Zack, Lorenzo, and Carly are absolutely
crushing it. Allow me to make an impassioned plea for not missing their work.

When you think “essential services,” you might think water, electricity, and hospitals — but internet connectivity is increasingly important as the
infrastructure that ties together the fabric of society. As the conflict between Israel and Hamas continues, internet connectivity in Gaza took a severe hit.
Palestinian internet service provider NetStream reportedly collapsed due to a severe shortage of fuel supplies, while other providers such as Paltel and Mada Al
Arab are also facing serious connectivity issues.
</item 15>

<item 16>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
It also puts legal obligation on larger platforms — including X — to mitigate risks from disinformation. So the fast-moving and bloody events unfolding in
Israel and Gaza are offering a real-world test of whether the EU’s rebooted rulebook is big and beefy enough to tackle X’s most notorious shitposter. Who, since
last fall, is also the platform’s owner.

Since taking over Twitter (as it was then), Musk has painted the largest target on X when it comes to DSA enforcement on account of a series of changes he’s
pushed out that make it harder for users to locate quality information on X.

This includes ending legacy account verification and turning the Blue Check system into a game of pay-to-play.
</item 16>

<item 17>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Manara has around 100 software engineers in Gaza, some working remotely for tech companies in Silicon Valley/Europe.

Montauk said one software engineer who works at Upwork disappeared for several days, until being found alive.

Dalia Awad, whose Medium post about getting into Google from Gaza went viral in 2021 (it was at one point #1 on Hacker News and tweeted by Paul Graham),
returned to Gaza after her internships at Google and Datadog to graduate from university. She had a full-time job offer at Datadog in Paris but decided to stay
home in Gaza and look for a remote job so she could be close to family.

On Tuesday she wrote to Montauk, saying: “Tonight was the worst night ever. My family and I are good, thankfully. The bombing was everywhere and we couldn’t
know where it was because there was no internet. Many of my friends lost their houses in the Rimal area.
</item 17>

<item 18>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Mike Butcher, Frederic Lardinois, Anna Heim and Kyle Wiggers also contributed to this report.
</item 18>

<item 19>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
By today, Cosgrave appeared to walk back his statement. “We are devastated to see the terrible killings and the level of innocent civilian casualties in Israel
and Gaza,” Cosgrave wrote, nine days Hamas invaded Israel. “We condemn the attacks by Hamas and extend our deepest sympathies to everyone who has lost loved
ones. We hope for peaceful reconciliation.”

Under so much fire, however, he subsequently dug in his heels, tweeting afterward: “To repeat: War crimes are war crimes even when committed by allies & should
be called out for what they are. I will not relent.”

Damage has been done to Cosgrave and the Web Summit brand in the interim.

“Hard to take this statement at face value — given all the tweets @paddycosgrave has been liking over the last few days. I saved several of them on the attached
google doc (so we have a record when the @WebSummit PR team asks him to delete them),” said Josh Kopelman, the founder of First Round Capital.
</item 19>

<item 20>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Technology is, without question, a giant part of Israel’s economy. In 2022, it contributed more than 18% of the country’s GDP, the most of any single sector,
according to the latest annual report from the Israel Innovation Authority.

A total of 14% of Israeli citizens work in high tech, which in a country of just 9.2 million people works out to about 1.3 million. The active number of
startups in the country is 9,000 (third-highest in the world after the Bay Area and NYC) and these startups have collectively, in the last five years, brought
$95 billion into the country by way of venture capital.

Combining the business development of startups with larger tech companies in the country — Intel, Microsoft, Nvidia, Google and many others have operations in
Israel — they collectively exported $71 billion last year, 48.3% of the total amount exported across all industries.
</item 20>

<item 21>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
“As if there’s better moderation for those languages, and more careless moderation for Arabic content.”

Stone declined to comment on allegations of Meta disproportionately flagging Arabic news content, instead directing TechCrunch to the updated newsroom post —
which did not directly address the allegations.

And as the Intercept reported, Instagram and Facebook are flagging images of the al-Ahli Hospital, claiming that the content violates Meta’s Community
Guidelines on nudity or sexual activity.

The Community Guidelines are enforced inconsistently, particularly when it comes to content related to Palestine. Al Saadi recently tried to report a comment
that said she should be “raped” and “burned alive” — left in response to her comment on a CNN post about the conflict — but in screenshots reviewed by
TechCrunch, Instagram said that it didn’t violate the platform’s Community Guidelines against violence or dangerous organizations.

“The restrictions on content, especially the content that relates to Palestine, is heavily politicized,” Abukhater said. “It feeds into the bias against
Palestinian narrative genuinely.
</item 21>

<item 22>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
Levy describes these moments as intensely frustrating. He recounts, "In a BBC interview, the interviewer told me 'Hamas denies what you are saying,' and you see
the frustration on my face when I tell her that of course Hamas denies this. Hamas denies that it is even holding hostages. Hamas massacres, beheads, rapes,
burns families, and then, day and night, denies that it did this.

"Some journalists around world see that Hamas continues to lie about the biggest things when the whole truth is in front of everyone's eyes, and they continue
to echo the lies. This is not only a kinetic war in Gaza, it is also an information war."

Two months now, Levy has been fighting in this arena with the tools at his disposal. "We are fighting to make it clear to the world that the information coming
out of Gaza comes either directly from Hamas or from independent reporters and photographers that are part of the system in Gaza.
</item 22>

<item 23>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
“Even their family life and the sort of very mundane everyday actions suddenly become acts of resistance in the face of this ubiquitous surveillance apparatus
that underpins much of how apartheid is exacted on Palestinians,” Mahmoudi added.

In addition to the daily impact on Palestinian life that the vast surveillance network in the West Bank has had, there have been longer-term ramifications.
According to the report, Amnesty International’s Digital Verification Corps analyzed and verified the authenticity of 15 videos that showed Palestinians being
detained “where surveillance technologies appeared to have been used for registration, identification or recording”. In one instance, Israeli police posted a
video showing how they were able to identify a protester they had been monitoring through closed-circuit television (CCTV) cameras. They then showed that police
officers were able to pick the particular individual out of a crowd, according to Mahmoudi.

“In protests in particular, regardless of you being in a crowd, you’re subjected to potentially being picked out and identified and persecuted,” he said.
</item 23>

<item 24>
After warning, the EU opens investigation into X over alleged disinformation (TechCrunch, 2023-10-13T00:38:56+00:00)
X has been pushing a so-called Community Notes feature — which crowdsources additional context to add to questionable tweets — as its main response to
disinformation risks.

By Thursday afternoon, Hamas’ attack had killed more than 1,200 people, per the Israeli Military, and at least 1,537 people had been killed in Gaza by Israel’s
retaliatory strikes, according to the Gaza Ministry of Health.

Returning to the EU process, X has until October 18 to provide the bloc with information about “the activation and functioning of X’s crisis response protocol”;
and until October 31 to respond to its other requests.

“Based on the assessment of X replies, the Commission will assess next steps,” the Commission wrote. “This could entail the formal opening of proceedings
pursuant to Article 66 of the DSA.”

It also noted the regulation includes powers to impose fines for “incorrect, incomplete or misleading information in response to a request for information”.

“In case of failure to reply by X, the Commission may decide to request the information by decision.
</item 24>

<item 25>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
“In the three days following October 7, we removed or marked as disturbing more than 795,000 pieces of content for violating these policies in Hebrew and
Arabic,” it wrote. “As compared to the two months prior, in the three days following October 7, we have removed seven times as many pieces of content on a daily
basis for violating our Dangerous Organizations and Individuals policy in Hebrew and Arabic alone.”

In light of the dialled up attention on and concern about the situation, Meta says it’s possible non-violating content may be removed “in error”.

“To mitigate this, for some violations we are temporarily removing content without strikes, meaning these content removals won’t cause accounts to be disabled,”
it notes. “We also continue to provide tools for users to appeal our decisions if they think we made a mistake.”

Compliance with the bloc’s Digital Services Act (DSA) kicked in for Meta in August as the owner of a so-called very large online platform (VLOP).
</item 25>

<item 26>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
Following a content moderation warning from European Union regulators earlier this week, Meta has published an overview of how its responding to risks on its
social media platforms stemming from the Israel-Hamas war.

Its blog post covers what it frames as “ongoing efforts”, with some existing policies and tools for users rehashed. But the company confirms it’s made some
changes in light of fast moving events in Israel and Gaza.

These include what it says is a temporary expansion of its Violence and Incitement policy in order to prioritize the safety of Israelis kidnapped by Hamas.

Under this change Meta says it will be removing content that “clearly identifies hostages when we’re made aware of it, even if it’s being done to condemn or
raise awareness of their situation”. “We are allowing content with blurred images of the victims but, in line with standards established by the Geneva
Convention, we will prioritize the safety and privacy of kidnapping victims if we are unsure or unable to make a clear assessment,” it added.
</item 26>

<item 27>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
“This has inevitably strained many businesses,” he said.

Lazer Cohen, whose company Concrete Media works with many startups, says people are contributing however they can, but the businesses need to keep running, too.

“Looking at our clients and my agency, 10-25% of Israeli team members have been called up to reserve duty,” he said. Others on the team are helping by donating
blood, hosting survivors of the attacks, packing supplies for soldiers or covering for a team member who was called up.

The economy matters, too

While everyone is concerned about the war and its fallout, startup founders and their investors also recognize the importance of keeping these businesses going.
For most Israeli startups, the customer base is global and for many, their go-to-market teams are in the U.S. and hence not directly affected by the war. The
current situation may slow down product development but won’t directly affect sales in the short run.

While customers have been understanding for the most part, Cohen says that companies are working to continue operating under difficult conditions.
</item 27>

<item 28>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
He points out that several of his employees have been called to active duty, but those who weren’t are beginning to concentrate on work again in spite of the
circumstances.

Shuly Galili, founding partner at venture capital firm UpWest, says the situation is complex, but companies are doing their best to navigate the challenges of
operating in war conditions. “People are being called up,” she said, adding that there are some startup denizens, who are in the U.S. and are looking to get
back and serve, but responses to the war extend beyond military service. “At this point many who are not called to serve are volunteering to provide equipment,
medical supplies and food. Many technical developers are building tech to manage logistics and help communities deal with the aftermath of the situation,” she
added.

“The call for reserve duty has affected a notable percentage of our workforce. I’d estimate that at least 10% of our citizens have either enlisted or
volunteered for the army,” said Kfir ben Shooshan, founder and chairman of scooter startup Inokim.
</item 28>

<item 29>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices Instagram users suspect Meta of shadowbanning content about
Palestine. The platform has a history of inherent bias.

Earlier this year, Palestinian-American filmmaker Khitam Jabr posted a handful of Reels about her family’s trip to the West Bank. In the short travel vlogs,
Jabr shared snippets of Palestinian culture, from eating decadent meals to dancing at her niece’s wedding.

“I hadn’t been in a decade, so it’s just like, life abroad,” Jabr told TechCrunch.

“I would get [anti-Palestine] comments,” she recalled. “And I couldn’t respond [to them] or use my account for 24 hours. I wasn’t even posting anything about
the occupation. But fast forward to now and the same shit’s happening.”

In the aftermath of Hamas’ attack on Israelis, Israel’s retaliatory airstrikes and total blockade — cutting access to electricity, water and vital supplies —
have devastated Gaza.
</item 29>

<item 30>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
With the fence as protection, manned deployment for Gaza border settlements was cancelled, (in any case, these had been reduced immediately after Operation
Protective Edge), units deployed in the area were reduced, replaced with cameras and other electronic means.

"When relying on technology, the expectation is that it will warn of the dangers and threats," Barnea says. "When the thinking is that you don't need soldiers
because there are monitors, you expect in advance that you will receive the warning about the threat via the technological means and no one imagines a situation
in which the observation array would be neutralized. On the contrary, it is seen as invulnerable. The problem begins when the enemy is also exposed to these
means: RCWS are great, they are important and cost millions, but they are visible to everyone, and everyone knows where they are. Once you begin believing that
the fence will stop all the relevant threats, you think even half a battalion on standby is enough.
</item 30>

<item 31>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
Meta did not respond to TechCrunch’s request for comment about the mistranslation. Abukhater said that Meta told 7amleh that a “bug” caused the mistranslation.
In a statement to 404 Media, a Meta spokesperson said that the issue had been fixed.

“We fixed a problem that briefly caused inappropriate Arabic translations in some of our products,” the statement said, “We sincerely apologize that this
happened.”

As the war continues, social media users have tried to find ways around the alleged shadowbanning on Instagram. Supposed loopholes include misspelling certain
words, like “p@lestine” instead of “Palestine,” in hopes of bypassing any content filters. Users also share information about Gaza in text superimposed over
unrelated images, like a cat photo, so it won’t be flagged as graphic or violent content.
</item 31>

<item 32>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
The world is watching the humanitarian crisis in Gaza unfold in real time through firsthand accounts documented on, of all places, Snapchat.

Israel has retaliated against Hamas’ October 7 attack with unprecedented force against the Palestinian territory, claiming over 9,000 Palestinian lives
according to Gaza Health Ministry numbers reported by the Associated Press.

The Committee to Protect Journalists reports that at least 30 journalists have been killed since Israel’s bombardment and total blockade of the region began,
and journalists in Gaza say that without consistent access to food, water and power, it’s becoming “impossible” to continue reporting. Misinformation about the
escalating violence is rampant on social media.

Amid calls for a ceasefire, TikTok and X (formerly Twitter) users are urging followers to view the devastation of Gaza for themselves on Snap Maps, which has
displayed hot spots throughout northern Gaza since the Israeli airstrikes started last month. You don’t need an account to view Snap Map — the desktop version
of the map is publicly accessible.
</item 32>

<item 33>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
None of the authorities ever took the risk of relying on advanced technologies."

The fence that, until October 7, separated Israel and the Gaza Strip was completed in December 2021, 60 years after construction of the Berlin Wall began. It
was intended to protect against a major security threat, but in practice it was much leaner than that. The fence was almost unmanned by soldiers, and relied
mainly on sensors, above and below ground, surveillance cameras, and vehicle patrols. And, of course, there was no surrounding minefield.

After Operation Protective Edge in 2014 revealed that Hamas forces were able to penetrate the Gaza border settlements at several points via underground tunnels,
it was decided in 2016 to build a defense line focused on this threat called "the anti-tunnel barrier" that would replace the existing fence.
</item 33>

<item 34>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
The UN has warned of “devastating humanitarian consequences” from these latest moves. A total blockade on the territory is being enforced with fuel, food and
water running out. Israel says it won’t lift the restrictions unless Hamas frees all hostages.

Speaking to Ryan Sturgill, an American national and former head of the Gaza Sky Geeks (GSG) accelerator run by sponsor Mercy Corps, an NGO aid organization, the
situation on the ground appears dire, after waves of shelling by the Israeli military.

“The area around the the Mercy Corps building, which housed Gaza Sky Geeks, has been leveled. The structure is standing but blown out. The front of it is sort
of ripped off,” he said.

Gaza Sky Geeks is the largest tech hub in Palestine, providing a wide range of tech training at scale. In 2022, 5,000 coders and developers from across the West
Bank and Gaza graduated from the program.
</item 34>

<item 35>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
It’s also possible to make bank transfers to Judea and Samaria, and the fundraising activity hasn't stopped, because while the fighting is going on, they’re
continuing to fill their reserves for ‘the day after’ [the war]. We realize they’re raising funds for their continued operations. Hamas is taking advantage of
the current sympathy for the Gazans’ situation, and is using online platforms, both of organizations whose business is crowdfunding, and also through the
creation of fictitious projects to raise funds: throw-pillows, jewelry and whatnot, and more."

All this happens openly, for all to see, in Europe, and other places around the world. "Hamas and Islamic Jihad carry out recruitment operations under the guise
of humanitarian aid campaigns, and use Telegram, Twitter, Facebook, Instagram and TikTok to disseminate their announcements. The facade is always supporting
humanitarian goals, but in practice it's about channels for funding individuals and entities connected directly to Hamas or Islamic Jihad."
</item 35>

<item 36>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Palestine’s growing tech industry has been literally blown apart by the war between Israel and Hamas

Gaza, despite being one of the most economically challenged regions in the world, has ironically always been a tech hub — not only for Palestine and
Palestinians, but also for the world: International companies have, for many years, sought out a presence there to collaborate with talented tech freelancers
and the startups that gradually emerged from the region. For example, according to sources who helped build those bridges, Nvidia, famed for its role in the new
AI boom, has been working with at least 100 engineers from the region for years. (Tragically, the initiative to employ Palestinians in this outsourcing was that
of Mellanox founder Eyal Waldman, whose daughter was brutally murdered in the attacks by Hamas).

Since at least 2008, TechCrunch been covering technology companies out of Palestine, some serving their direct audience, some serving the tech world
internationally.
</item 36>

<item 37>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
Snap Map has served as an alternative source of eyewitness accounts during times of social unrest, as young people increasingly perceive news media reporting as
“biased.” Trust in legacy media is waning in younger generations — a 2022 Pew Research Center survey found that American adults under 30 trust information from
social media nearly as much as they trust information from national news outlets. A report conducted by the Knight Foundation earlier this year concluded that
perceptions of political bias in news have increased, and young people hold more negative perceptions of news media than their predecessors. Younger people also
consume the most online news, but report the lowest trust in national news outlets.

Although Snapchat isn’t immune to misinformation, it’s worth noting that spreading fake content via Our Story isn’t as easy as reposting a video on X or TikTok.
Users can upload content from their camera roll to their own Stories, but it won’t be eligible for Our Stories. Snap encourages users to “capture what’s
happening” around them to increase their chances of making it to Our Stories.
</item 37>

<item 38>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
It's amazing to see every day when we all assess the situation, how all these bodies put their egos aside and I'm proud to be a part of it. If any channel wants
an official spokesperson for the Israeli government, then we will be there because we cannot abandon the battlefield."

The world does not make life easy for Israel's spokespeople, to say the least, compared with the ease with which the Hamas narrative is adopted. "I remember an
interview the day after the bluff about the Al-Ahli hospital, which the Palestinians claimed had been hit by an Israeli missile, killing 800 civilians, but in
the end it turned out that it was actually by a splinter group of Islamic Jihad, and that no hospital was destroyed and certainly not 800 people were killed. I
explained to them in Sky News that Hamas lies and makes up numbers and the reporter asks me almost speechless with surprise, if I doubt Hamas' numbers."

Levy describes these moments as intensely frustrating.
</item 38>

<item 39>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
“There is no doubt that in the long run — a year or more — Israel’s tech ecosystem will emerge from this war, stronger, bigger, with more investment and returns
for investors,” he said. “Israel’s tech ecosystem has well proven its resilience in past conflicts with Hamas. Israel is focused on deep tech, semiconductors,
AI, mobility, fintech, cybersecurity, quantum, agtech, the cloud, devops, clean energy and so much more and as the future unrolls, these areas will grow in
importance and Israel will continue to play a leading role in all of them.”

Oren Yunger, managing partner at GGV, says his firm will do what it takes to make sure that the Israeli startups in his company’s portfolio don’t go bankrupt
due to the war.

“I can say with absolute confidence — even if we don’t know how long it’s going to take and who’s going to be affected — I am 100% sure that none of our
companies will go bust as a result from this moment in time,” he said.
</item 39>

<item 40>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
Look at the difference between the living conditions just a few miles away. The people of Gaza are posting these publicly for us to see and share. Please listen
to them. These are all from today. You can check yourselves pic.twitter.com/L7LWjigk5t — 𝓜 ❀ ◓ (@uchihassasusaku) October 29, 2023

Snap Map first launched in 2017 as a location-sharing feature that lets users see where their friends are posting Stories from, displayed on an interactive map.
Users can also share their content to “Our Story,” a collaborative public archive of Stories posted from popular locations, which are displayed as hotspots on a
“heat map.” If many users are posting Stories from around the same location, like a music festival, it’ll show up on the heat map.

In the years since Snap Map launched, it’s become an unexpected resource for keeping up with current events and highlighting political protests.
</item 40>

<item 41>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
"Despite the clear threat posed by Gaza, the decision makers preferred to avoid a policy that would mean returning a large part of the country's population to
the reality of air raids and disrupted daily routines. The bottom line: the Iron Dome did not change the essential strategic situation; as firepower from the
Gaza Strip developed, so did the terrorist organizations’ ability to control daily life in Israel’s hinterland, hold it hostage, and restrain Israel from taking
proactive measures against them."

"Why didn't the relative success of the Iron Dome translate into the even more important strategic achievement of restoring Israel's freedom of action against
Hamas in the Strip?" asks Ortal rhetorically, and names several factors. "The first, like any other operational system, Iron Dome is also not perfect. The enemy
studies it and develops its own challenges against it, and the decision makers recognized the fact that the State of Israel is not hermetically protected.
Second, the enormous cost involved in deploying and operating [Iron Dome] batteries significantly impedes a policy based on continuous rounds of violence.
</item 41>

<item 42>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
That strategy has seen Israel pummeling the “Gaza Strip” with bombs to eradicate it of Hamas and to get its hostages back. Over 1,500 people in Palestine so far
have been killed as a result. The tech industry in Israel — the country’s biggest export and its biggest single contributor to GDP — is also taking a big knock,
but inevitably the impact on the smaller and more fragile ecosystem in Gaza has been significantly more serious. The physical, economic and societal destruction
resulting from that leaves any future for the tech industry there in doubt.

Quite simply, there is no escaping the consequences of the war for anyone, let alone tech workers.

“What is happening to tech in Gaza is that Israel is crunching it. Obliterating it,” one source inside the territory told TechCrunch.

Israel has now amassed soldiers near the north of Gaza, ahead of an expected ground offensive into the densely populated enclave. About 1.1 million people
living in northern areas have been told to leave in the next day.
</item 42>

<item 43>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
We want to reiterate our devastation for the loss of innocent life in Israel and Gaza. We strongly condemn the horrific attacks by Hamas on Israelis. Web
Summit’s mission is to connect people and ideas changing the world from all around the globe. The more voices we have from around the world, the more we can
help change the world for the better,” she added. “We are saddened to hear that some Israelis in the tech community will no longer be attending Web Summit. We
regret any hurt caused and extend our deepest sympathies to everyone who has lost loved ones. We hope for peaceful reconciliation.”

The spokesperson said that last year’s event attracted about 71,000 people and this year it’s on track to “max out” at 70,000.

A public page in Notion titled “techcondemingterror” is tracking the growing response. It now includes press clippings, comments from a number of leaders in
Israel’s technology industry and comments.
</item 43>

<item 44>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
“Snap Maps is a WEALTH of real-time information and is an important source for all journalists who aren’t on the ground right now,” X user inejmydarling posted.

Snap didn’t provide TechCrunch with hard data, but confirmed to TechCrunch that since October 7, the company has seen a “moderate” increase in submissions to
public Stories from Gaza. The company also said that more people from around the world are viewing content from the region. In the weeks since Israel’s blockade
of the territory began, screen recordings of the map, which displays bright red hotspots throughout northern Gaza, have been shared online.

In recent videos posted from Gaza City on Thursday night, for example, users recorded bombings from their windows. Videos posted from the previous morning
showed smoke rising from remaining buildings, demolished neighborhoods and people crowding around medical vehicles for treatment.

I’m begging you guys to please PLEASE check snap maps. Look at the difference between the living conditions just a few miles away.
</item 44>

<item 45>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
Meta forbids support of terrorist organizations, like most social media companies based in the U.S., but struggles to moderate content around it, from user
discourse to journalistic updates. This policy, along with the company’s partnership with Israel to monitor posts that incite violence, complicates things for
Palestinians living under Hamas’ governance. As EFF points out, something as simple as Hamas’ flag in the background of an image can result in a strike.

Jillian York, the director for international freedom of expression for EFF, blames automation and decisions made by “minimally trained humans” for the
inconsistency. Meta’s zero tolerance policy and imprecise enforcement often suppress content from or about conflict zones, she said. The site’s moderation
issues have negatively affected multiple non-English speaking regions, including Libya, Syria and Ukraine.

“These rules can prevent people from sharing documentation of human rights violations, documentation of war crimes, even just news about what’s happening on the
ground,” York continued.
</item 45>

<item 46>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Thirdly, as long as the rockets are intercepted in the skies over Israel, and not the skies over Gaza, the Israeli home front is forced to experience sirens,
security rooms and shelters, and disrupted routine living. In other words, even the complete success of the Iron Dome left daily life on the home front in the
hands of the terrorist organizations."

In 2018, Ortal wrote about "the barrier" that, "it would be wrong to assume it will turn out to be more immune than its predecessors. The longer as we delay
cutting the direct connection between the Hamas rockets and those of our other enemies, who make extensive use of this method of operation, and the idea of
attacking our territory, the longer we will be condemned to watch from the sidelines and look at their constant enhancement."

A strategic surprise

In the months leading up to October 7, the former head of the Planning Division, Major General (Res.)
</item 46>

<item 47>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
The entire Gaza Strip went dark before my very eyes,” she said. “I’m just going to spend the next few days uploading all of the content I have from Snapchat,
from the people themselves.”
</item 47>

<item 48>
After warning, the EU opens investigation into X over alleged disinformation (TechCrunch, 2023-10-13T00:38:56+00:00)
In response to the EU’s warning earlier this week, X CEO Linda Yaccarino released a letter saying that a leadership group had been convened to consider X’s
response and “tens of thousands” of pieces of content had been removed, along with “thousands” of posts and “hundreds” of accounts linked to terrorist groups,
violence or extremism.

She also said the company formerly known as Twitter is responding to law enforcement requests but claimed it had not received any requests from Europol at the
time.

Today @lindayaX responded to @ThierryBreton’s letter detailing our work in response to the terrorist attack on Israel. pic.twitter.com/yZtaOVGpHG — Global
Government Affairs (@GlobalAffairs) October 12, 2023

In further remarks via X’s safety account, the company reported that there had been more than 50 million posts globally over the past two days that referenced
the weekend’s terrorist attack, underlining the scope of content generated.
</item 48>

<item 49>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
"The Israelis must be totally losing it right now."

the strategic planning that must have gone into this against one of the most high tech occupation and surveillance systems in the world will be studied by many,
the Israelis must be totally losing it right now https://t.co/oUX2rokEjh — Rania Khalek (@RaniaKhalek) October 7, 2023

Tarik Cyril Amar said: "And the intel, and the special forces training... both areas where Israel mythology will be very upset indeed."

And the intel, and the special forces training... both areas where Israel mythology will be very upset indeed. — Tarik Cyril Amar (@TarikCyrilAmar) October 7,
2023

Mjoachim, another user, said that Israel's defence forces have lost their fame. He said the IDF lost an army base, a general was captured right out of his
house.
</item 49>

<item 50>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
When reached for comment about these recent claims of shadowbanning, a representative for the company pointed TechCrunch to a Threads post by Stone.

“We identified a bug impacting all Stories that re-shared Reels and Feed posts, meaning they weren’t showing up properly in people’s Stories tray, leading to
significantly reduced reach,” Stone said. “This bug affected accounts equally around the globe and had nothing to do with the subject matter of the content —
and we fixed it as quickly as possible.”

But many are frustrated that Meta continues to disproportionately suppress Palestinian voices. Leen Al Saadi, a Palestinian journalist currently based in Jordan
and host of the podcast “Preserving Palestine,” said she is used to “constantly being censored.” Her Instagram account was restricted last year after she posted
a trailer for the podcast’s first episode, which discussed a documentary about Palestinian street art under occupation.

“Palestinians are currently undergoing two wars,” Al Saadi said. “The first is with their legal occupier.
</item 50>

<item 51>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
The US had put stock in Israeli intelligence regarding Hamas in recent years and hadn’t monitored it independently.

The human factor

The technological concept is, of course, not limited to the border fence, or to intelligence, and is not just a product of Operation Protective Edge. For years,
the IDF has been praising the ethos of a small and smart army, implicitly if not explicitly. In recent years, it has publicized countless technological projects
and present itself as a high-tech army: establishing a technological division, called Shiloh, to coordinate the development of technologies for all branches of
the army, and with the Directorate of Defense Research & Development (IMOD DDR&D or MAFAT).
</item 51>

<item 52>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
“And so I think that is what is the most problematic right now about that particular rule, and the way that it’s enforced.”

Over the 13 days leading up to the ceasefire between Hamas and Israel, 7amleh documented more than 500 reports of Palestinian “digital rights violations,”
including the removal and restriction of content, hashtags and accounts related to the conflict.

Meta blamed some of the instances of perceived censorship to technical issues, like one that prevented users in Palestine and Colombia from posting Instagram
Stories. It attributed others to human error, like blocking the hashtag for Al-Aqsa Mosque, the holy site where Israeli police clashed with Ramadan worshippers,
because it was mistaken for a terrorist organization. The company also blocked journalists in Gaza from WhatsApp without explanation.

The same month, a group of Facebook employees filed internal complaints accusing the company of bias against Arab and Muslim users. In internal posts obtained
by BuzzFeed News, an employee attributed the bias to “years and years of implementing policies that just don’t scale globally.”
</item 52>

<item 53>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Many of my friends lost their houses in the Rimal area. There is no wifi internet, we connect to the cellular data on our phones but it’s only 2G and it
connects for a few minutes then cuts off. We can only send Whatsapp messages. So we can’t really read news on social media. In the morning we saw these videos
from our friends who shared it on whatsapp but it takes FOREVER to download a video of a few seconds.”

Montauk said Awad had not responded to her in the past day.

Montauk, a former director of Gaza Sky Geeks, said: “Before this escalation, the Gaza tech scene was growing. I was just in Riyadh and met companies that hire
entire software development teams in Gaza. Upwork and other Silicon Valley companies are now hiring software engineers remotely from Gaza. In addition, some had
left to work abroad at companies like Google, Amazon, Qualtrics, etc.
</item 53>

<item 54>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
It omitted the events (and casualties) of the weekend.

That stirred debate, but Cosgrave didn’t acknowledge that the numbers were out of date or comment about the attacks in Israel. He instead proceeded, over the
next several days — between posts about Qatar, political comments related to Ireland, and rugby reactions — to put out several more posts, all highlighting the
opinion that Israel was taking an unjust approach.

As the posts racked up a range of alarming and extreme responses on both sides of the argument, Cosgrave doubled down. On Friday, he noted he was “shocked by
the rhetoric and actions of so many Western leaders” in supporting Israel. But as attention mounted, the rejections to Web Summit started, too.

Some of the highlights (or I guess you could say, lowlights):

David Marcus said he would never again attend, sponsor or speak at another Web Summit event. “Saddened by your ill-informed stance. You could’ve taken a more
nuanced one, condemning these atrocities and calling for restraint.
</item 54>

<item 55>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
“It feeds into the bias against Palestinian narrative genuinely. It really takes the balance against Palestinians in a situation where there’s a huge asymmetry
of power.”

A history of suppression

Content about Palestine is disproportionately scrutinized, as demonstrated during the last severe violent outbreak between Hamas and Israel two years ago. Amid
the violence following the May 2021 court ruling to evict Palestinian families from Sheikh Jarrah, a neighborhood in occupied East Jerusalem, users across
Facebook and Instagram accused Meta of taking down posts and suspending accounts that voiced support for Palestinians.

The digital rights nonprofit Electronic Frontier Foundation (EFF) described Meta’s actions in 2021 as “systemic censorship of Palestinian voices.” In its 2022
report of Palestinian digital rights, 7amleh said that Meta is “still the most restricting company” compared to other social media giants in the extent of its
moderation of the Palestinian digital space.
</item 55>

<item 56>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
You could’ve taken a more nuanced one, condemning these atrocities and calling for restraint. That would’ve been acceptable,” wrote David Marcus, the longtime
fintech entrepreneur and Meta executive, in a tweet yesterday. “You chose to support terrorists. As such I’ll never attend/sponsor/speak at any of your events
again.”

“Will refuse to work with anyone who speaks at this conference in Qatar for the rest of my career,” chimed in Keith Rabois, the Founders Fund partner and
entrepreneur.

Ori Goshen, the co-founder and co-CEO of AI21 Labs, announced on LinkedIn that he would no longer be giving a keynote at Web Summit.

“It’s bad enough that summit CEO Paddy Cosgrave didn’t see fit to express horror at the sickening atrocities committed by Hamas on October 7th,” he said. “But
as immoral as that is, Paddy Cosgrave chose to not only ignore these but instead post something against the policies of the Israeli government.
</item 56>

<item 57>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
She added that a number of buildings in Gaza that are key to the tech industry there, such as Burj Al-Watan, had been destroyed by Israeli airstrikes and that
the tech industry is not the first priority for people in the urgent situation. “How can you possibly detach from the distressing reality and cling to the
remaining shreds of hope for your business?”

Mohammad Alnobani is a Palestinian founder of The Middle Frame, an Arab stock image platform powered by AI tools that aims to shatter stereotypes about the Arab
world through images and reducing bias in AI.

He told me he was on his way back from the One Young World Summit in Belfast, speaking about peace and reconciliation, and about to reach the borders to cross
to Palestine to get back to his family, when the war broke out.

“The borders closed down and I had to turn around and go back to Jordan,” he said. “I am still there, continuously checking on my family in Jerusalem, and
trying to reach out to my connections in Gaza.”
</item 57>

<item 58>
Israel's blockade of Gaza means that a region the size of Philadelphia faces a real risk of starvation, says Peace Studies scholar (Fortune,
2023-10-13T19:50:48+00:00)
Some Republican politicians have said that UNRWA has “cozied up” to Hamas. And an internal UNRWA ethics committee has accused top staff at the agency of “sexual
misconduct, nepotism, retaliation … and other abuses of authority” that created a toxic work environment.

Meanwhile, since the war between Israel and Hamas began on Oct. 8, more than 1,500 Gazans have been killed and more than 5,300 injured, while Hamas attacks have
killed more than 1,300 people in Israel and injured about 3,200 others.

International aid groups and European Union officials have called for a humanitarian corridor to be set up in Gaza – meaning a protected path specifically for
civilians, aid workers and necessary basic items to pass through safely back and forth from Gaza to Israel and Egypt. So far, there are no clear plans for such
a protected pathway.

Topher L. McDougal is Professor of Economic Development & Peacebuilding, University of San Diego.
</item 58>

<item 59>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Sturgill said that as well as the intensely difficult conditions in Gaza, which is being hit by Israeli missiles, the situation in Ramallah is “super tense. I
feel like the situation is going to get significantly worse there over the coming weeks.”

Iliana Montauk, co-founder and CEO of Manara — a social impact startup funded by Y Combinator, Seedcamp, Reid Hoffman, Eric Ries, Marc Benioff, Paul Graham, and
Jessica Livingston, among others — told TechCrunch via email that connectivity has decreased significantly in the past 24 hours.

“Though Gaza has been bombed many times before, this time is completely different for the tech sector for several reasons. Electricity was cut off to the entire
[Gaza] strip. A significant amount of infrastructure has been bombed (including both ISPs and many tall apartment buildings that hold cell phone towers). Entire
middle-class neighborhoods are being destroyed.”
</item 59>

<item 60>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
They told themselves, we have B-52 bombers, there's no way we can't win."

Technological sophistication and the massive investment in intelligence means have greatly increased the IDF's visual intelligence gathering capabilities,
according to former IDF Intelligence Directorate head General (ret.) Aharon Ze'evi-Farkash. "I'm sure it doesn't come at the expense of human sources, but as
time goes by, gathering visual intelligence is easier than human sources and they bring better results. It's hard to bring in a Palestinian 'Ashraf Marwan,' the
agent who passed the information to Israel before the Egyptian attack in 1973. It’s a problem because the human source is essential to provide an interpretation
of the rest of the information that’s received, and to make decisions. Golda knew who Marwan was and expected to hear what he would say about the Egyptian
deployment in the south." At the same time, according to "The New York Times" a year before the attack, the IDF stopped monitoring Hamas' radio communications
last year.
</item 60>

<item 61>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Entire middle-class neighborhoods are being destroyed.”

She said in the past if an entire neighborhood got destroyed, it was usually one bordering Israel and a poorer area, thus less impacting the tech sector.

“The tech sector is almost completely unable to function in Gaza right now,” she said. “Most people are in too much danger to be able to work; some have
evacuated three times in the past 24 hours, moving from friend’s house to family house, because each neighborhood they end up in is the next one being bombed.
They usually receive warnings to evacuate their homes 10 minutes before a bombing, so they don’t sleep and monitor the situation constantly ready to evacuate in
a minute’s notice.

“Most people have lost cell phone connections and internet access completely, or have some access to 2G only on their cell phones. Electricity is no longer
being provided even for a few hours a day now, and people are running out of gas for their generators,” she added.
</item 61>

<item 62>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
In another recent tweet-response Musk can also be seen chipping into another conversation in which an X user has commented on a screengrab of an apparent
exchange of threats between Iran’s supreme leader, Ayatollah Khamenei, and an official Israeli government account in relation to the war — with Musk writing:
“Amazing to see this exchange!”

The irony here is Musk’s destruction of Twitter’s legacy verification of notable accounts means you can’t, at a glance, be sure if the exchange really happened.
</item 62>

<item 63>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
“As we come out of the initial shock and horror of the attack, many tech workers and executives see it as their duty to keep the tech industry up and running.
Technology is Israel’s biggest export and the main engine of our economy and with a long and difficult war ahead, it’s crucial that we keep working and
innovating,” he told TechCrunch.

Sharon Seeman, a partner at YL Ventures, says that it’s important that companies maintain communication with customers. “Ensuring the continuity of business
operations is vital for Israeli startups in maintaining their customer relationships,” she said.

What might be a more tricky situation will be when startups come around to the inevitable cadence of their existence: raising money to scale their operations,
and then doubling down and scaling those operations. Should the region and country continue to be at war, how will that play out with would-be startup investors
and the LPs of startup investors?

OurCrowd founder and CEO Jon Medved believes that in the long run, the Israeli startup ecosystem will remain reslient.
</item 63>

<item 64>
Gen Z just saw the worst war in Israel in 50 years break out all over the internet, but they were raised on 'disturbing images' (Fortune,
2023-10-10T20:17:09+00:00)
The “disturbing images” warning is one that Gen Z, the first fully digital native cohort, is used to encountering on their lingua franca: social media posts. On
Saturday, the Islamic militant group Hamas launched an unprecedented attack on Israel, resulting in the worst war the region has seen in 50 years. In three
days, more than 1,500 people have died on both sides, and graphic, difficult-to-watch videos have blanketed the internet—from Israeli civilians being captured,
tortured, and killed by Hamas militants, to Palestinian civilians screaming in grief, and people on both sides attending to their dead and injured among the
rubble.

If Gen Z feels like they’ve seen it all, in some ways, they have. This generation, ages 11 to 26, has already lived through numerous historic events, ranging
from a once-per-century pandemic, to the Jan. 6 insurrection—an event unseen for centuries in American politics.
</item 64>

<item 65>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
Although the situation remains precarious, connectivity eventually was partially restored. There are indications that the U.S. government is putting pressure on
Israel to restore internet connectivity in Gaza.

Meanwhile in India, Apple has notified several prominent Indian lawmakers and journalists of potential state-sponsored attacks on their iPhones, just months
ahead of the country’s general elections. The individuals targeted include opposition leader Rahul Gandhi, key Congress party figure Shashi Tharoor, and leaders
from several other influential political parties.

Atlassian issued a warning about a critical security flaw that could result in significant data loss for its customers. Notably, this product was recently the
target of Chinese state-sponsored hackers. Atlassian has not yet detailed how the flaw can lead to data loss but has urged customers to patch against the flaw
immediately.

There’s more:

About flippin’ time, too: Apple has recently fixed a longstanding vulnerability in its iOS software that undermined a privacy feature. Security researchers
found that the feature, introduced in iOS 14, was not working as intended.
</item 65>

<item 66>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
We are in a constant battle against this phenomenon. In recent years, Israeli authorities have designated several currency service providers in Gaza as conduits
facilitating the transfer tens of millions of dollars a year to terrorist organizations in Gaza."

Another way to transfer money is trade. Transferring goods, or inflating their value. For example, only days ago, containers of goods worth hundreds of
thousands of shekels were seized at Ashdod Port, which were destined for Hamas merchants in Nablus and other cities, with the proceeds intended to go on to
finance Hamas operations. Another example is the 23 tons of chocolate bars that were seized in August 2021 in a joint operation by the NBCTF, AMAN, and the Tax
Authority at the Nitzana Border Crossing between Israel and Egypt. It was suspected that the snack bars, destined for Gaza, were purchased with terror financing
funds, with the proceeds from their sales earmarked for Hamas.

Another affair that was uncovered, combined trade and hawala.
</item 66>

<item 67>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Published by Globes, Israel business news - en.globes.co.il - on November 5, 2023.

© Copyright of Globes Publisher Itonut (1983) Ltd., 2023.
</item 67>

<item 68>
Israel's prince of public diplomacy (Globes English | Israel Business Arena, 2023-12-03T12:50:26+00:00)
At the same time his look of astonishment and raised eyebrows have become a popular meme and WhatsApp sticker. "If you would have told me several weeks ago that
people would make memes of my face I wouldn't have believed it. But joking aside, we are here to explain the story of Israel abroad, if along the way there are
amusing moments that allow people to enjoy a funny moment amid all the darkness and gloom we are experiencing, then let the joke be on me."

Are you are asked many questions that smack of antisemitism, or lack of understanding and support for Israel's position?

How long have you got? I was asked by the BBC in a radio interview whether there is CCTV evidence that the hostages are in Shifa Hospital and what medical
treatment were they receiving. I was asked by Sky News about why Yahya Sinwar was releasing hostages, even though Israel is bombing Gaza and I had to explain
that it was because Israel is bombing Gaza.
</item 68>

<item 69>
How Chinese firm linked to repression of Uyghurs aids Israeli surveillance in West Bank (The Guardian, 2023-11-11T16:00:39+00:00)
Amnesty surveyed two West Bank neighborhoods, East Jerusalem and Hebron, where Israeli settlers have set up homes in violation of international law, and found
that facial-recognition systems “are providing the Israeli authorities with powerful new tools for curbing freedom of movement … adding further layers of
technological sophistication to the system of apartheid that Israel is imposing on Palestinians”.

The Amnesty report identified dozens of Hikvision devices in the old city in East Jerusalem, nearly 40 of which were found on security infrastructure and
illegal settlements in the Silwan neigborhood. The devices were “operated by Israeli police and by private settlers” and were “mounted to military
infrastructures and residential areas in and around the old city of East Jerusalem, in particular Damascus Gate, the Armenian quarter, the Muslim quarter, and
Silwan”.

The report is newly relevant in the weeks after the 7 October Hamas attacks that the Israeli government said killed 1,400 people.
</item 69>

<item 70>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
Web Summit, the big tech conference brand that runs events in several cities and whose 70,000 person flagship event in Lisbon is taking place next month, is
running into a wall — a wall of outrage. Founders, investors and others from the technology community in Israel have gone ballistic over comments made by the
founder and figurehead of Web Summit, Paddy Cosgrave, related to the fighting underway across Israel and Gaza, specifically his criticism of Israel’s
retaliatory actions.

Now, the anger with Cosgrave has gone viral, and today it looked like it was about to overrun promotion efforts for Web Summit.

The situation also highlights how Israel’s tech industry, the country’s most valuable and arguably best-known export, built on business development and
relationships, has been willing to cut those ties in the battle of public opinion in this most polarizing of conflicts.

“Here in Israel, we’re basically now in rage mode after the first week of shock and awe,” one tech source told TechCrunch.
</item 70>

<item 71>
WebSummit derailed by founder’s public fight with those supporting Israel in Hamas conflict (TechCrunch, 2023-10-16T21:14:56+00:00)
“We ain’t got time to f_ck around with anyone remotely suggesting Israel needs to sit it out and not put an end to Hamas.”

It all started the day that Hamas busted through Israel’s walls and rampaged through villages and a music festival on a murdering and pillaging spree, killing
1,400 people, mostly civilians. Hamas, the ruling party in the Palestinian territory, is considered a terrorist organization by the U.K., U.S. and other
countries; they also took 199 hostages back into Gaza.

On that day, Cosgrave was in Doha, Qatar, the city where Web Summit will be holding its newest event in four months’ time. As some were taking to social media
to express shock, or sympathy, or in some cases, advocating for restraint, some took more critical stances. Cosgrave, for his part, posted data on X of the
human cost of the Israel-Palestine conflict between 2008 and 2023. It omitted the events (and casualties) of the weekend.
</item 71>

<item 72>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
Urgent letter to @elonmusk on #DSA obligations ⤵️ pic.twitter.com/avMm1LHq54 — Thierry Breton (@ThierryBreton) October 10, 2023

Graphic videos apparently showing terrorist attacks on civilians have been circulating on X since Saturday, along with other content, including some posts that
purport to show footage from the attacks inside Israel or Israel’s subsequent retaliation on targets in the Gaza Strip but which fact-checkers have identified
as false.

The Hamas attacks on Israeli civilians and tourists, which took place after militants inside Gaza managed to get past border fences and mount a series of
surprise attacks, have been followed by Israel’s prime minister declaring “we are at war” and its military retaliating by firing scores of missiles into the
Gaza Strip.
</item 72>

<item 73>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
Making sure everyone is OK

The founders and operators that we spoke to stressed after they ensured the safety of their teams, they have gingerly started to approach how to resume work.
It’s not a simple formula.

“Currently, the emphasis is on finding a balance between supporting Israeli team members, some of whom want to keep working to clear their minds a little from
what’s happening, and some who cannot even think of working,” Omer Davidi, CEO & co-founder, BeeHero, an Israeli agritech startup, told TechCrunch. “The
priority is to focus on core company operations, especially in the short term, as we await a clearer understanding of the unfolding situation,” Davidi said.

Yonatan Cohen, co-founder and CTO of Quantum Machines, says that the war is clearly affecting people, but they are returning to work. “I can’t deny that we all
had trouble concentrating on work during the first few days of the war, ” he said.
</item 73>

<item 74>
Israel’s startup ecosystem: down but not out (TechCrunch, 2023-10-13T19:10:07+00:00)
The world is still coming to terms with Hamas’ deadly attacks on Israelis last weekend — and everything else that has unfolded so far in the aftermath,
including the barrage of retaliation strikes on Gaza.

Undoubtedly, the ramifications for the technology ecosystem pale in comparison to the human toll that the fighting is taking, on both sides. But when
considering how the wider region will weather the destruction, and one day recover, it’s an important industry to consider. Please also read here about how this
is playing out for Palestinians in Gaza and beyond. And a below, we show how a look at how the situation is playing out in the startup ecosystem in Israel sheds
light on its impact to the country as a whole.

In such a small country, just about everyone knows someone who was directly affected by the attacks, or someone involved in the subsequent defense and
retaliation — and often all three.

Technology is, without question, a giant part of Israel’s economy.
</item 74>

<item 75>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Last time I was in Gaza a year ago, almost everyone I talked to asked me how they could get a job and leave Gaza. They were worried about more bombings and
wanted to bring their children up in a place without such a high risk. These people just want to live normal lives.”

Those who are living in the West Bank say the activity in Gaza has had an inevitable impact.

“For a Palestinian young woman like me living in the West Bank, I can confirm that there has been a noticeable freeze in terms of activity,” said Leen Abubaker
of Flow Accelerator and co-founder at Sawaed19. “Tech companies are either operating on a very limited scale, with employees struggling to reach their offices
in the West Bank due to unsafe roads blocked by Israeli occupation forces and settlers, or they have been forced out of business entirely in Gaza.”
</item 75>

<item 76>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Nvidia, and other international companies, has outsourcing operations in Palestine. Apple has outsourcing operations, Microsoft has R&D, and they would even
like to see those expand. There’s companies that had 200 developers sitting in offices in Ramallah,” he said.

“I’ve talked to all of the heads of these different offices; most of them are in in Israel. They are very positive people who want to try to support the tech
industry there and those efforts have been working well and growing,” he added.

Indeed, one of the main Palestinian VC funds, Ibtikar, had recently raised its second fund of $30 million.

High-growth companies emerging from Palestine include Mena Analytics (data analytics, invested in by Flat6Labs); Olivery (last-mile logistics, Flat6Labs, Gaza
Sky Geeks Ibtikar Fund); Coretava (employee and customer loyalty); and SellEnvo (an Amazon fulfillment partner).
</item 76>

<item 77>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
It provides a sense of personal security that will allow this beautiful region to continue to grow."

"The concept underlying the construction of an advanced technology fence relates to the Second Lebanon War, when Hezbollah surmounted a high fence with a
ladder," says Yehoshua Kalisky , senior researcher at Tel Aviv University's Institute for National Security Studies (INSS). "This was the reference scenario.
There was no thought that they would use aircraft here to cross it or that they would come with a heavy machinery, and simply breach it."

The illusion of superiority

On the morning of Saturday, October 7, the above-ground section of the barrier turned out to be completely insubstantial, as was its fundamental concept of
defense. Using drones easily purchased on the Internet, Hamas disabled both the cameras transmitting images to control room monitors in real time, and the (See
and Fire) long distance stationary remote controlled weapon stations (RCWS).
</item 77>

<item 78>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
"Qatar transferred suitcases of cash to Gaza through Israel. Everyone knows this. This money allegedly went to pay salaries and civilian needs (education,
health, infrastructure), and therefore Israel transferred it, so it’s incorrect to say that it all went to fund terrorism."

From money-changers to chocolate

How have these billions reached the Gaza street, and Hamas over the years? There are quite a few methods, including cryptocurrencies and trade. But the main and
easiest method for money transfer to Gaza is hawala.

Ostrovitch-Levi explains, "Most of the money does not reach Gaza physically through the border crossings, but via hawala, a financial channel that is based on
trust and connections, and enables the transfer and exchange of funds between countries, without the cash physically passing through them. It’s a channel for
transferring the funds raised in other countries. In Gaza there are all sorts of wealthy individuals who can transfer large amounts in cash to Hamas upon
receiving request from entities abroad."

How does the method work?
</item 78>

<item 79>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
There had been a second line of defense, observation balloons, but for unknown reasons, all three had stopped working some weeks before the attack, and repairs
were postponed until "after the holidays."

Israel’s drone warfare fleet, which is capable of jamming signals of a hostile drone, and the attack drone fleet, known for warfare against incendiary balloons,
also did not work for unknown reasons, and dozens of Hamas drones operated without interruption. The IDF's Iron Beam high energy laser (HEL) interception
system, which was developed for such cases, among other things, has not yet entered into operational activity after many years of development. All allowed the
Hamas terrorists to quickly reach the IDF bases along the Gaza border, disable the information and communications technology (ICT) systems, neutralizing the
ability to call reinforcements without arousing much suspicion at IDF Kirya headquarters in Tel Aviv.

Above all there was a sense of security and belief in technology and the sophisticated barrier’s ability to prevent any form of intrusion.
</item 79>

<item 80>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
His co-founder, Raya Fatayer, is in Ramallah, staying at home with her baby and husband, not able to travel.

“Our fellow entrepreneurs in Gaza had their homes demolished by air strikes, some we can’t even reach anymore since the electricity is out and they have no
power,” he said. “Dealing with the situation while trying our best to move forward with our work is a daily challenge.”

He said this outbreak of hostilities with Israel is clearly different: “Before, every time Gaza faced air strikes, we knew that certain areas were almost safe.
Clearly today, nobody is safe.”

(This piece was later edited to include relevant information about the attacks by Hamas).
</item 80>

<item 81>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Silicon Valley had taken an increasing interest in Palestine as a tech hub, but like the ecosystem itself, it’s nascent: To date, those working in the region
estimate that as much as $10 million has been invested in the Palestinian tech ecosystem.

Notably, in 2017, Salesforce founder and CEO Marc Benioff joined Silicon Valley luminaries in backing the first-ever coding academy to be created in Gaza.

Gaza Sky Geeks, an Alphabet-backed initiative based in Gaza that provides pre-seed investments, training and technology resources to Palestine’s Gazan
population, has been a beacon of entrepreneurship in the region.

All of that is now effectively gone, like the buildings in Gaza itself.

Israel is currently retaliating militarily against the attacks on its people, on its soil, and the hostages subsequently taken by Hamas — the ruling
organization in Gaza that kidnapped at least 150 people and took them into Gaza during brutal attacks on Israel last weekend that killed 1,300 people.
</item 81>

<item 82>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
In an article five years ago, Ortal, currently in active military service an unavailable for interview, wrote, "Israeli restraint as regards proactive thwarting
of offensive capabilities in the Gaza Strip stems from a clear Israeli strategy that strives to reduce the influence of the enemy on the current routine of life
in Israel, even at the price of worsening of the threat in the future." Ortal pointed out that this policy was natural and that "a Western nation cannot lead
its life in an endless state of emergency. But alongside the understanding of the need for a containment policy, it must be recognized that the risks are high,
as evidenced by the steeply worsening intensity of conflicts between Israel and the terrorist organizations in Gaza."

According to Ortal, in recent decades, Hamas and Hezbollah developed ballistic missiles and terror tunnels in response to Israeli policy that sought minimal
friction with the enemy through separation and withdrawal from the security zone in southern Lebanon, and the Gaza Strip.
</item 82>

<item 83>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
“The first is with their legal occupier. The second war is with the entire Western media landscape, and when I say the entire landscape, I mean social media.”

Meta’s alleged shadowbanning

Instagram users accuse Meta of suppressing more than just Stories related to Palestine.

Creators say engagement on their posts tanked specifically after they publicly condemned Israel’s response to the Hamas attack as excessively violent. Some,
like Jabr, say they were restricted from posting or going live, while others say Instagram flagged their content as “sensitive,” limiting its reach. Users also
allege their posts were flagged as “inappropriate” and removed, even if the content adhered to Instagram’s Community Guidelines.

Meta’s representative didn’t address the other accusations of censorship beyond just Story visibility and did not respond to TechCrunch’s follow-up questions.
When asked for comment, Stone directed TechCrunch to Meta’s updated newsroom post, which said Meta identified and fixed a “bug” that prevented users from going
live.
</item 83>

<item 84>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
X should have “proportionate and effective mitigation measures” in place to tackle “the risks to public security and civic discourse stemming from
disinformation,” he also says.

Instead, the platform appears to be turning into an engine of disinformation — one that’s demonstrably enabled the very swift amplification of a smorgasbord of
toxic fakes around the Israel-Hamas war. Falsehoods that may be trying to manipulate opinion around the conflict, or otherwise exploit horrific events to drive
engagement (clickbait) or for even more bleak, cynical and potentially harmful ends.

“Public media and civil society organisations widely report instances of fake and manipulated images and facts circulating on your platform in the EU, such as
repurposed old images of unrelated armed conflicts or military footage that actually originated from video games. This appears to be manifestly false or
misleading information,” writes Breton. “I therefore invite you to urgently ensure that your systems are effective, and report on the crisis measures taken to
my team.”
</item 84>

<item 85>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Technology greatly influences our way of thinking and is seen as the answer to everything - only no one ever asks themselves what the vulnerabilities are, and
what is the backup plan for the doomsday scenario when the technology layer collapses."

Barnea compares Israel’s sense of technological superiority with US activity during the Vietnam War between 1965 and 1968. "The Americans relied on massive
aerial bombardment with precision bombs and napalm bombs that burned huge areas, and advocated the "scorched earth" concept. They convinced themselves that the
Vietcong could not withstand it. In practice, the North Vietnamese army studied the American activity. It dug tunnels, moved equipment and people between
bombings, eventually enabling it to reach the important bases in the south of the country, and overwhelm the Americans. In fact, the US military so believed in
the damage it was causing that they reported a far greater number of casualties on the other side than the actual number, which in turn created an illusion of
victory.
</item 85>

<item 86>
Palestine’s growing tech industry has been literally blown apart by Israel’s war on Hamas (TechCrunch, 2023-10-14T07:46:27+00:00)
Video evidence (and pictured above) posted on LinkedIn shows a blown-out building with the Mercy Corps sign.

“Who knows what’s going to happen. The offices are destroyed, the fiber lines are destroyed. The universities are destroyed. Three main universities in Gaza
that produce all the computer science grads are leveled. I don’t even know if people will ever be able to go back to Northern Gaza after what’s happening
today.The educational institutions that are there are gone,” Sturgill added.

He had been helping Palestinian tech startups raise capital in the West Bank and Gaza since January.

“Until now, there had been a pretty significant growth. A lot of companies in Saudi Arabia have been setting up back offices [in Palestine] for development for
all sorts of new companies and even apps that are now growing in the Gulf, because Saudi has been growing so quickly on the tech front. Nvidia, and other
international companies, has outsourcing operations in Palestine.
</item 86>

<item 87>
Israel thwarts Hamas on the financial battlefield (Globes English | Israel Business Arena, 2023-11-19T19:05:30+00:00)
We don't always know the results."

"Gaza could be more beautiful than Dubai "

The network to block terror financing funds includes many entities, including private citizens. "The world's financial intelligence authorities are now at the
heart of this struggle, and we’re working together to thwart the financing channels that we’ve located. In addition, we’ve been approached by many experts from
the private sector; people with intelligence experience because they’ve worked in these organizations, or have high-tech experience, and have mobilized like
crazy. Israeli entrepreneurs in Silicon Valley have contacted us; they write code, search for information, and give us lots of information. We aggregate and
examine everything."

IMPA is charged with rooting out the sources of funding for terrorism, working together with the National Bureau for Counter Terror Financing of Israel (NBCTF)
in the Ministry of Defense, which is the coordinating body of all activities to thwart terror financing, the Shin Bet, Military Intelligence Directorate (AMAN),
and all other relevant intelligence and security agencies.
</item 87>

<item 88>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
“We’re also aware of Hamas’ threats to broadcast footage of the hostages and we’re taking these threats extremely seriously. Our teams are monitoring this
closely, and would swiftly remove any such content (and the accounts behind it), banking the content in our systems to prevent copies being re-shared,” it
added.

Other steps taken by Meta to respond to the situation in Israel and Gaza include making it less likely that its systems will actively recommend potentially
violating or borderline content and to reduce the visibility of potentially offensive comments; and applying hashtag blocking to render certain terms related to
the conflict non-searchable on its platforms. Its blog post does not specify which hashtags Meta is blocking in relation to the Israel-Hamas war.

Meta’s blog post also says it established a special operations center staffed with experts, including Arabic and Hebrew speakers, to dial up its ability to
quickly respond to content report.

It also says it’s taking feedback from local partners (such as NGOs) on emerging risks — and claiming to be “moving quickly to address them”.
</item 88>

<item 89>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
Most recently, Instagram users accused Meta of “shadowbanning” their Stories about Palestine.

It’s the latest in a lengthy history of incidents on Meta platforms that reflect an inherent bias against Palestinian users in its processes, as documented by
years of complaints from both inside and outside the company. The company may not intentionally suppress specific communities, but its moderation practices
often disproportionately affect Palestinian users.

For instance, Meta struggles to navigate the cultural and linguistic nuances of Arabic, a language with over 25 dialects, and has been criticized for neglecting
to adequately diversify its language resources. The company’s black-and-white policies often preclude it from effectively moderating any nuanced topic, like
content that discusses violence without condoning it. Advocacy groups have also raised concerns that Meta’s partnerships with government agencies, such as the
Israeli Cyber Unit, politically influence the platform’s policy decisions.
</item 89>

<item 90>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
Penalties for failing to comply with the pan-EU regulation can reach as high as 6% of global annual turnover — which, in Meta’s case, could run to multiple
billions.

The social media giant is not alone in being warned by the bloc over content concerns attached to the Israel-Hamas war: Elon Musk’s X has been singled out for
even greater attention here — with the bloc issuing both an “urgent” warning earlier this week and following that with a formal request for information about
its compliance approach.

TikTok has also received a warning from the EU about DSA content risks related to the conflict.

This report was updated with details about the operational timeline for the DSA crisis response mechanism coming into operation
</item 90>

<item 91>
Meta says it’s prioritizing livestreaming checks during Israel-Hamas war (TechCrunch, 2023-10-13T12:43:45+00:00)
Meta also says it’s prioritizing checks on livestreaming functions on Facebook and Instagram — including watching for any attempts by Hamas to use the tools to
broadcast footage of captured Israelis or other hostages.

In a particularly disturbing report on Israeli media this week, which was widely recirculated on social media, a girl recounted how she and her family had
learnt about the death of her grandmother after Hamas militants had uploaded a video of her dead body to Facebook, apparently using her own mobile phone to post
the graphic content to the dead woman’s Facebook page.

“We recognize that the immediacy of Live brings unique challenges, so we have restrictions in place on the use of Live for people who have previously violated
certain policies. We’re prioritizing livestream reports related to this crisis, above and beyond our existing prioritization of Live videos,” Meta wrote,
highlighting measure it took in the wake of the 2019 Christchurch attacks in New Zealand when a single shooter livestreamed a killing spree that targeted two
mosques on Facebook.
</item 91>

<item 92>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
During the last violent outbreak between Hamas and Israel in 2021, a report commissioned by Meta and conducted by a third party concluded that the company’s
actions had an “adverse human rights impact” on Palestinian users’ right to freedom of expression and political participation.

Meta communications director Andy Stone declined to comment on the record, and pointed TechCrunch to Meta’s newsroom post about the conflict, which was updated
on Oct. 18 with a statement addressing the shadowbanning claims.

“Our policies are designed to keep people safe on our apps while giving everyone a voice,” the post stated. “We apply these policies equally around the world
and there is no truth to the suggestion that we are deliberately suppressing voice … We can make errors and that is why there is an appeals process for people
to tell us when they think we have made the wrong decision, so we can look into it.”

The belief that Meta shadowbans, or limits the visibility of, content about Palestine is not new.
</item 92>

<item 93>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Ortal points out that between Operation Pillar of Defense in 2012 and Operation Protective Edge in 2014, Israel significantly reduced targeted countermeasures
against terrorist operatives, and none focused on Hamas operatives. According to his analysis, this was because, prior to the Iron Dome coming into use in 2011,
the most dangerous threat posed by Gaza developed in the period preceding Operation Protective Edge. The understandings that Israel reached with Hamas in 2012
were made "to stop the fighting", Ortal says, and to get life back to normal as quickly as possible. This, after air raid sirens sounded in Tel Aviv and
Jerusalem for the first time since the Yom Kippur War, and the education system shut down for more than a week.

Even after Iron Dome, Israel found it difficult to stand up against the significant disruption of daily life on the home front.
</item 93>

<item 94>
People are turning to Snap Map for firsthand perspectives from Gaza (TechCrunch, 2023-11-03T17:24:18+00:00)
The submission guidelines say that the company looks for “Snaps that provide a window into everyday life.”

Users are also turning to Snapchat for information about Gaza as accusations of shadowbanning Palestinian content fuel distrust in platforms like Instagram and
Facebook. Meta’s policies aren’t dissimilar to Snap’s Community Guidelines, which prohibit pornographic content, content that advocates or advances terrorism
and content that portrays gratuitous or graphic violence. Allegations of censorship against Snapchat aren’t as frequent as they are against Meta’s platforms,
but many users are still urging others to screen record Stories posted from Gaza in case they are taken down.

Some are also concerned that internet access in Gaza, which was partially restored after Israel imposed a communications blackout, will be cut again. TikTok
creator divergentredhed posted that she watched the blackout happen in real time on Snapchat.

“Right there in Gaza it was like a hotspot of Snapchat Stories. It was yellow and green and red … all of it just went dark. The entire Gaza Strip went dark
before my very eyes,” she said.
</item 94>

<item 95>
&#039;Massive intel failure by Mossad&#039;: Hamas&#039; surprise attack on Israel shocks internet (Business Today | Latest Stock Market And Economy News India,
2023-10-07T15:37:43+00:00)
Truly disturbing acts of terror directed at civilians".

Some of the images coming out of Sderot over the last few hours are reaching degrees of horror that I dont really think I can use words to properly describe.
Truly disturbing acts of terror directed at civilians. — OSINTtechnical (@Osinttechnical) October 7, 2023

Commenting on the coordinated attack, Rania Khalek, a journalist, said that the strategic planning that must have gone into this against "one of the most
high-tech occupation and surveillance systems in the world" will be studied by many. "The Israelis must be totally losing it right now."
</item 95>

<item 96>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
Although harassment and abuse are still rampant on Instagram and Facebook, he said, the company has been responsive to suspending accounts with patterns of
targeting other users.

The company has also made more contact with regional Palestinian organizations since 2021, York added, but it’s been slow to implement recommendations from EFF
and other advocacy groups. It’s “very clear” that Meta is not putting the same resources behind Arabic and other non-English languages, York said, compared to
the attention Meta gives to countries that have the most regulatory pressure. Moderation of English and other European languages tends to be more comprehensive,
for example, because the EU enforces the Digital Services Act.

In Meta’s response to the report, Miranda Sissons, the company’s director of human rights, said that Meta was “assessing the feasibility” of reviewing Arabic
content by dialect. Sissons said that the company has “large and diverse teams” who understand “local cultural context across the region,” including in
Palestine.
</item 96>

<item 97>
Israel's defense undone by reliance on technology (Globes English | Israel Business Arena, 2023-11-05T13:35:33+00:00)
Iron Dome was so successful it not only supported the decision-making process but fundamentally changed it. Up until October 7, it served as a very successful
plaster to threats to a sovereign state, because what legitimacy would a state leader have for going to war when no citizens were harmed?"

Brigadier General Eran Ortal, until recently the commander of The Dado Center for Interdisciplinary Military Studies, a military research center subordinate to
the Operations Directorate, also believes that various technological measures such as the Iron Dome, and the barrier, influenced decision-making in Israel. In
his estimation, these helped the political echelon conduct a policy of military restraint towards the Gaza Strip, which in turn allowed Hamas to strengthen and
gain offensive capabilities.
</item 97>

<item 98>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
In response to the escalating violence, Meta said that it is closely monitoring its platforms for violations and may inadvertently flag certain content, but it
never intends to “suppress a particular community or point of view.” Content praising or supporting Hamas, which governs Gaza and is designated as a terrorist
organization by the United States and the European Union, is expressly forbidden on Meta’s platforms.

As the humanitarian crisis in Gaza grows more dire, many social media users suspect Instagram of censoring content about the besieged Palestinian territory,
even if that content doesn’t support Hamas. Users have also complained that they’ve been harassed and reported for posting content about Palestine, regardless
of whether or not it violates Meta’s policies. Jabr, for example, suspects that Instagram restricted her for 24 hours because other users reported her Palestine
travel videos. Most recently, Instagram users accused Meta of “shadowbanning” their Stories about Palestine.
</item 98>

<item 99>
Meta has a moderation bias problem, not just a ‘bug,’ that’s suppressing Palestinian voices (TechCrunch, 2023-10-19T23:43:15+00:00)
“It happened to all my friends, too,” she continued. “Then we noticed that posting a random pic would get higher views. So by posting a random pic, then a
pro-Palestine post, would increase the views.”

Another Instagram user based in the United Kingdom, who also asked to stay anonymous out of fear of harassment, said that his view count returned to normal when
he posted a cat photo.

“My stories went from 100s of views to zero or a handful,” he said. “I’ve had to post intermittent non-Gaza content in order to ‘release’ my stories to be
viewed again.”

It isn’t just Stories. The Arab Center for Social Media Advancement (7amleh), which documents cases of Palestinian digital rights violations and works directly
with social media companies to appeal violations, told TechCrunch it has received reports of Instagram inconsistently filtering comments containing the
Palestinian flag emoji. Users report that Instagram has flagged comments containing the emoji as “potentially offensive,” hiding the comment.
</item 99>

<item 100>
EU fires urgent warning at Elon Musk’s X over illegal content and disinformation following Hamas attacks (TechCrunch, 2023-10-10T23:47:38+00:00)
This video certainly doesn't show a new air assault on Israel by Hamas militants, because it's actually from the video game Arma 3. pic.twitter.com/IcX7xs8QDp —
Shayan Sardarizadeh (@Shayan86) October 9, 2023

Last night, we saw a totally false claim about Israel bombing a church in Gaza go viral, thanks to multiple blue tick accounts repeating an unverified claim
that had no evidence to back it up. Musk has created a fundamental issue with Twitter's credibility in moments of crisis. https://t.co/T70G2oNDZH — Eliot
Higgins (@EliotHiggins) October 10, 2023

The problem for Musk is the DSA regulates how social media platforms and other services that carry user-generated content must respond to reports of illegal
content like terrorism.

It also puts legal obligation on larger platforms — including X — to mitigate risks from disinformation.
</item 100>
=== END ITEM id=b203667eb89ba494 ===
