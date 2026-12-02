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

=== ITEM id=1cbe1e7a199aaae8 ===
Gold sentences and facts:
Sentence 0: Following Federline’s comments, Spears’s attorney Mathew Rosengart said in a statement obtained by Variety that Federline has created “legal issues” for himself, after posting private videos of Spears sternly speaking with her children without her consent.
  Fact 0.0: Spears's attorney Mathew Rosengart made a statement following Federline's comments.
  Fact 0.1: The statement was obtained by Variety.
  Fact 0.2: Rosengart said Federline has created 'legal issues' for himself.
  Fact 0.3: Federline posted private videos of Spears sternly speaking with her children.
  Fact 0.4: Spears did not consent to Federline posting the videos.
  Fact 0.5: Rosengart's statement was made after Federline posted the videos.
Sentence 1: He also posted footage of a call allegedly asking the sex worker he could film her, which she approved for an extra fee.
  Fact 1.0: Federline also posted footage of a call.
  Fact 1.1: The call allegedly involved Federline asking the sex worker if he could film her.
  Fact 1.2: The sex worker approved filming for an extra fee.

Retrieved items:
<item 1>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“Whether he realises it or not, Mr Federline has not only violated the privacy and dignity of the mother of his children, he has undermined his own children,
whose privacy he should protect,” the statement read. “Putting aside his ITV interview, Mr Federline’s ill-advised decision to post an old video of his 11 and
12-year-old children was cruel, bottom of the barrel stuff. It was abhorrent.”

“In addition to demeaning himself and violating societal norms, he has now also created various legal issues for himself, including, but not limited to,
implicating cyber-harassment and cyber-bullying statutes, among other things.”

The Woman in Me hits shelves in the US and UK on 24 October.
</item 1>

<item 2>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
In the couple’s initial divorce settlement, which was finalised in July 2007, they were granted joint legal and physical custody over their two children.

Singer Britney Spears with ex-husband Kevin Federline in 2006 (Getty Images)

Spears suffered a mental breakdown in 2008 and was placed on a 5150 psychiatric hold, leaving Federline to retain sole custody of their boys. In February of
that year, Spears entered into a conservatorship with her father Jamie Spears, who took complete control over her assets.

Since Spears and Federline’s divorce, it seemed the two were amicably co-parenting their sons when they were seen supporting their boys at their soccer and
football games. Federline moved on to his now wife Victoria Prince. The two share daughters Jordan Kay, 12, and Peyton Marie, nine.

In 2018, things took a turn when Federline requested an increase of $20,000 a month more child support payments from Spears.
</item 2>

<item 3>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
After months of court discussions, Federline rejected Spears’s child support proposal and instead doubled his request to $40k a month. A settlement was finally
reached between the two parties in September 2018, with Spears increasing her child support payments to Federline from $20,000 to $35,000 a month.

Amid her father’s health crisis and ongoing emotional distress, Spears voluntarily checked into a mental health treatment facility in 2019. After hearing the
news, Federline’s attorney Mark Kaplan told Entertainment Tonight: “Kevin commends Britney for recognising that she needs to take a step back and that she is
taking the reasonable steps to dealing with her situation in a responsible way. He wishes everyone well.” That same year, Federline was granted 70 percent
custodial rights and Spears 30 per cent.

After years with her father in control of her finances and personal life, Spears was finally granted freedom from her conservatorship in November 2021.
</item 3>

<item 4>
Kick streamers threatened to leave after Ice Poseidon’s September 21 livestream showed a sex worker startled by hidden streamers, trying to leave, and being
told she had been paid; CEO Eddie Craven posted laughing emotes. Poseidon said the encounter was legal and she consented to filming, but critics said she hadn’t
agreed to the prank. Kick removed him from promotional placement and promised policy reviews, but did not ban him. Some creators quit over safety and weak
moderation; others stay
</item 4>

<item 5>
YouTube demonetizes popular content creator SSSniperwolf after doxxing accusations (Polygon, 2023-10-25T18:18:06+00:00)
She posted an IG story right outside our home and deleted it.”

As Douglass’ fans waited for YouTube to respond, they scoured Shelesh’s content, looking for potential additional rule violations. Shelesh also posted updates
making light of the situation, including a since-deleted photo of her and her sister with the caption “We show up to ur house wyd??” and a post over Douglass’
tweet, captioned: “This creep has been harassing me for months then plays victim saying I threatened him when I just wanted to talk to him. I have no ill
intentions. It’s so sad when people have to constantly create drama to pay their bills.”

The incident inspired a series of videos and posts from influencers and commentary channels, with public opinion largely being in favor of Douglass. Of course,
the situation also inspired a fair few shitposts and memes — some of which were aimed at YouTube, encouraging the platform to respond.

Polygon reached out to Douglass, Shelesh, and YouTube and will update this story when we hear back.
</item 5>

<item 6>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
They now share two daughters, Jordan, 10, and Peyton, eight.

Adnan Ghalib: 2007 to 2008

Spears met British paparazzo Adnan Ghalib in 2007, shortly after she decided to shave her hair off in front of approximately 70 photographers. They only dated
for about a year, as the relationship ended in 2008.

In the 2021 Netflix documentary, Britney vs Spears, Ghalib spoke candidly about the romance, claiming: “It was a very simple, very easy relationship, you know?
But between her fans and everybody else, it was like I was the bad guy.”

The former couple split in 2008 after Ghalib reportedly pulled a pregnancy test-buying stunt for publicity. In 2009, Jamie Spears filed a restraining order
against Ghalib, which ordered the photographer to stay away from the singer and her family until 2012.
</item 6>

<item 7>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
Spears has previously been open about her co-parenting struggles with Federline. Last year, he claimed their children were keeping their distance from Spears,
who was embracing her newfound freedom following the end of her 13-year long conservatorship by posting several nude images on social media.

From marriage to divorce to co-parenting, here is a complete timeline of the drama between Britney Spears and Kevin Federline.

The “Toxic” singer and the former backup dancer began their whirlwind romance back in 2004, when Federline worked as a backup dancer for Justin Timberlake.
Federline recalled his first meeting with Spears to People back in 2008.

“I met her at a club in Hollywood, Joseph’s. Our eyes met and that was it. We just hit it off right away,” he said. “I learned real fast how much of a whirlwind
the press and everything was.”
</item 7>

<item 8>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“I learned real fast how much of a whirlwind the press and everything was.”

After just three months of dating, the two tied the knot in September 2004 during a surprise wedding ceremony in Studio City, California. Federline was 26 years
old at the time, while Spears was just 22. Earlier that year, Spears was also married to her childhood friend Jason Alexander, but their marriage was annulled
after just 55 hours.

The former couple welcomed their first child, son Sean Preston, weeks before their one-year wedding anniversary, and their second son Jayden James in 2006. At
the time, Federline was already a parent to his daughter Kori Madison, now 21, and son Kaleb Michael, 19, with ex fiancée Shar Jackson.

Just eight weeks after the birth of their second child, Spears filed for divorce from Federline in November 2006, citing “irreconcilable differences”.
</item 8>

<item 9>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
“I understand consent was in fact given by the woman on stream, but the premise alone was bad enough for a site seemingly focused on gaming/creative content,”
he said over DM.

He is one of many streamers who vowed to leave the platform in the aftermath of the incident.

In a thread announcing his departure, he apologized for his association with the platform, and told TechCrunch that he thought it would get better.

Bob acknowledged that the platform has had a string of controversies in its short existence — most recently, an offensive fake interview between white
supremacist sympathizer Adin Ross, accused sex trafficker Andrew Tate and a Kim Jong Un impersonator — and that seeing Craven laughing at the sex worker was
“more than enough to stamp out any hope that the platform intends to improve any of its policies.”

Rachel, who also makes cooking videos on YouTube, also decided to leave Kick despite the opportunities it gave her as a smaller creator.
</item 9>

<item 10>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
“I’m her first husband, I’m here to crash the wedding.”

After he was arrested for trespassing, vandalism, and battery, a security guard later revealed in court that when Alexander crashed the wedding, he also tried
to enter Spears’ bedroom.

Kevin Federline: 2004 to 2007

(Getty Images)

Kevin Federline and the “Gimme More” singer first met at a club in 2004, before they went on to start their relationship. After just three months of dating, the
two tied the knot in September of that year during a surprise wedding ceremony. Weeks before their one-year wedding anniversary, they welcomed their first
child, son Sean Preston.

In 2006, they welcomed their second son, Jayden James. At the time, Federline was already a father to his daughter Kori Madison, now 20, and son Kaleb Michael,
18, with ex-fiancée Shar Jackson.
</item 10>

<item 11>
Truth Behind Jake Paul Dating Dillon Danis’ Ex-girlfriend: Did MMA Star Break Up With Savannah Montano? (Essentially Sports, 2023-10-07T21:14:09+00:00)
Savannah, how you doing? What’s good?” However, Montano completely denied any relation with the Influencer boxer whatsoever. She responded to Paul’s stories
through a video and gave her side of the story.

She said, “I’m dead confused at some of you guys going, ‘Oh, but why did you answer his call?’ As if I have his f**king number saved in my phone! It was
literally a random number. You can literally see in the video, I’m like, ‘Who is this?’” So she denied the accusations of hooking up with Paul and even felt
disgusted by the speculations.

However, her current relationship status is unknown. Even three years later, many followers are still not convinced about her breakup with Dillon Danis.

Dillon Danis and Savannah Montano breakup reality

As of now, it’s not completely clear whether the couple is still together or not.
</item 11>

<item 12>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
While celebrities like Madonna, Paris Hilton, and Selena Gomez attended the festivities, Spears’ close family – her mother Lynne, father Jamie, sister
Jamie-Lynn, and her two sons – were not present at the nuptials.

Although their marriage last only 14 months, with Asghari filing for divorce in August this year, the actor and former dancer was previously praised by fans
over his continuing support for Spears amid her conservatorship and custody battle.

In August 2022, Federline claimed during an interview with ITV that their teenage sons found it “tough” seeing their mother sharing nude photos online, saying:
“I can’t imagine how it feels to be a teenager having to go to high school.”

Spears hit back at her ex-husband in a statement shared to her Instagram Stories responding to Federline’s “hurtful” comments.
</item 12>

<item 13>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“It saddens me to hear that my ex husband has decided to discuss the relationship between me and my children … As we all know, raising teenage boys is never
easy for anyone,” she wrote. “It concerns me the fact that the reason is based on my Instagram … It was LONG before Instagram … I gave them everything … Only
one word: HURTFUL.”

Asghari went on to accuse Federline of using their sons to “vilify” his wife, and claimed her ex-husband’s “gravy train will end soon, which probably explains
the timing of these hurtful statements.”

“There is no validity to his statement regarding the kids distancing themselves and it is irresponsible to make that statement publicly,” Asghari wrote on
Instagram.

Following Federline’s comments, Spears’s attorney Mathew Rosengart said in a statement obtained by Variety that Federline has created “legal issues” for
himself, after posting private videos of Spears sternly speaking with her children without her consent.
</item 13>

<item 14>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
He also posted footage of a call allegedly asking the sex worker he could film her, which she approved for an extra fee. Later in the clip, he tells Andy that
he can’t block the sex worker from leaving.

“Where’s the mention that you two were hiding in the room? Creepy as fuck,” Repzion, another creator who streams on Kick, replied. “Did she consent to that?
When she found that out, she left because she was uncomfortable. It’s shitty regardless.”

Kick has lured disenchanted Twitch streamers away from the platform with non-exclusive streaming deals, light moderation and a coveted 95/5 revenue split. The
platform is young, but its first year has been checkered with controversy — starting with its ties to a crypto gambling site also owned by Kick CEO Eddie
Craven. The most recent scandal is a wake-up call for many of its streamers — especially women who question if the platform is safe for them at all.
</item 14>

<item 15>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
The singer made a powerful testimony at her conservatorship hearing that June, where she spoke out for the first time about her experience, calling for those
involved to be “put in jail”. Following the testimony, Federline expressed his support for the singer, saying he “only hopes the best for her because when the
best for her is achieved, it’s the best for their kids.”

“The best thing would be for their mom to be healthy and happy,” his lawyer said in a statement at the time. “And if either of those things aren’t true, it
doesn’t provide for the best setting for custody to be exercised.”

Britney Spears poses with her sons Jayden James and Preston at Dodger Stadium in 2013 (Getty Images)

In June 2022, Spears married her longtime boyfriend Sam Asghari during an intimate ceremony at their Los Angeles home, just one month after the singer revealed
she suffered a miscarriage.
</item 15>

<item 16>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
The interactions with the sex worker took place in a living room, while Denino and fellow streamer Sam Pepper hid in an adjacent bedroom. The stream shows
another man, named Andy, paying the sex worker $500 and asking for her consent to film. When the encounter became physical, Denino and Pepper made noises behind
the door, which startled the woman. She tried to leave after receiving a text about the people in the other room, but Andy stopped her. When Andy reminded her
that he had already paid her, she said the encounter was “creepy.”

“Why is it creepy?” Andy said. “It’s you and me and no one else.”

In a post days later, Denino disputed claims of a “hidden camera” and alleged that the interaction was legal. Denino streamed from Brisbane, Australia, where
sex work is legal in licensed brothels or if a sex worker is working in private and alone.
</item 16>

<item 17>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Jacquelyn has been on the ground at the Southern District of New York courthouse, listening in to the trial in the same room as Bankman-Fried, so there was lots
to talk about.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Inside the SBF trial: Rebecca and Jacquelyn report on the second day of the SBF and FTX trial. The prosecution painted Bankman-Fried as someone who knowingly
committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud
or steal and basically got in over his head.
</item 17>

<item 18>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

It may be over a decade since Britney Spears and Kevin Federline ended their marriage, but the former couple continue to have their ups and downs when it comes
to co-parenting their two teenage sons, Sean Preston and Jayden.

Ahead of the release of the pop star’s memoir, The Woman in Me, which is due for release on 24 October, fans are anticipating Spears will share new details
about her relationship with her second husband, Federline.
</item 18>

<item 19>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream With little moderation, many question if Kick is safe. Others can't afford to
stop streaming.

Streamers are leaving Kick en masse in protest of the platform’s lack of safety guidelines, after a prominent creator streamed an encounter with a sex worker
without informing her that there were other people present. She was briefly prevented from leaving after she expressed discomfort, while Kick’s CEO posted
laughing emotes in the stream chat.

“It sucks to see a platform stand behind someone who clearly doesn’t respect sex workers or their safety,” Rachel, a streamer known as TheFoodieWaifu, told
TechCrunch. “This was a job for her and to them a game. This woman clearly was afraid and was just trying to work and be safe.”

Paul Denino, a creator also known as Ice Poseidon, streamed the encounter on September 21.
</item 19>

<item 20>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
The platform addressed the incident in a public post earlier this week, affirming that community and public safety “cannot be compromised” in content creation.

“We’re continuously learning where this balance sits and are making changes daily,” the post continued. “We appreciate our community for the continuous
feedback, both the good & the bad. We’ll keep you updated on upcoming changes to community guidelines and subsequent enforcement measures.”

Kick did not respond to TechCrunch’s request for comment. In a statement to 404 Media, the company said that they “continuously review and refine” its policies,
but may not disclose specific details “for privacy and confidentiality reasons.”

“We aim to maintain a fair and consistent approach to content moderation while respecting the privacy of our users and employees,” the statement said.

The company also removed Denino from the front page and featured category, which Bree, another Kick streamer, described as a “start.” Returning to Twitch isn’t
an option for her, she said, because of the harassment she faced on the platform.
</item 20>
=== END ITEM id=1cbe1e7a199aaae8 ===

=== ITEM id=924bc817dc85bed6 ===
Gold sentences and facts:
Sentence 0: India met with Australia for the very first time in this World Cup and lost the match by 162 runs.
  Fact 0.0: India met with Australia for the very first time in this World Cup
  Fact 0.1: India lost the match to Australia by 162 runs
Sentence 1: The current tour of India is not a multi-format series, but the defeat in the one-off Test marks Australia’s first loss in a four-day game since January 2014.
  Fact 1.0: The current tour of India is not a multi-format series
  Fact 1.1: The defeat in the one-off Test marks Australia's first loss in a four-day game since January 2014

Retrieved items:
<item 1>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
This innings, by Ponting, had famously created the conspiracy that he had Spring in his bat.

India gave up a tough fight, with Virender Sehwag making 82 runs off 81 balls and Rahul Dravid also scoring 47 runs off 57 balls. However, the lack of support
from the other batters led to India being bowled out within 234 runs. Brett Lee and Andrew Symonds took two wickets each as Australia lifted the World Cup for
the third time.

Also Read: India vs Australia, World Cup final in 2003 vs 2023: Can India change the course of history in the final?

2011, 2nd Quarter-Final, ICC Cricket World Cup, Ahmedabad

After so much dominance by the Australian side in the World Cups against India, India finally got their revenge in this World Cup as they defeated them by five
wickets.
</item 1>

<item 2>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
India moved to finals and beat Sri Lanka to win their second World Cup title.



2015 World Cup, against Australia

India were playing against Australia in the second semi-final of the 2015 World Cup in Sydney on March 26. Australia outplayed India in almost all departments
of the game.

Australian Man-of-the-Match Steve Smith (105 runs in 93 balls) and Aaron Finch (81 runs in 116 balls) were the guiding forces in taking Australia to 328 runs
for 7 wickets in 50 overs.

In reply, India needed a few big innings, but apart from skipper MS Dhoni (65 runs in 65 balls), Shikhar Dhawan (45 runs in 34 balls), and Ajinkya Rahane (44
runs in 68 balls), the batting order collapsed miserably as India lost the match by 95 runs.



2019 World Cup, against New Zealand

The cricket World Cup returned to England for the fifth time.
</item 2>

<item 3>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
In reply, Mohinder Amarnath played a useful innings of 46, while Yashpal Sharma scored a fine 61.

Sandeep Patil played a fiery innings of 51 not out in just 32 balls as India stormed into semifinals for the first time, beating England by six wickets with 5.2
overs to spare.

Also Read: ICC World Cup 2023: List of centuries; Most tons in World Cup so far

1987 Reliance Cup, against England

Four years later, the World Cup was being played outside England for the first time, and it was India which was hosting it.

In a co-incidence, India was against England in the semi-finals once again, at the Wankhede Stadium, Mumbai, on November 5.

This time, England's Man-of-the-Match skipper Graham Gooch smashed 115 runs in 136 balls to lay a solid foundation for his team's fighting total of 254 for 6
wickets.
</item 3>

<item 4>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Shikhar Dhawan scored a blistering 117 runs off 109 balls, with Virat Kohli joining in with 82 runs off 77 balls. In the second innings, Indian bowlers bowled
out the Australian side within 316 runs, with Bhuvneshwar Kumar and Jasprit Bumrah picking up three wickets and Yuzvendra Chahal picking two as India won the
match by 36 runs.

2023, 5th Match, ICC Cricket World Cup, Chennai

The most recent clash between these two sides happened in this World Cup. Australia won the toss, chose to bat first, and posted a target of 200 runs as they
were bowled in 49.3 overs. David Warner scored 41 runs off 52 balls, and Steven Smith scored 46 runs off 71 balls in that innings.
</item 4>

<item 5>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Also Read: ICC Cricket World Cup 2023 Prize Money: How much finalists, semi-finalists, and other teams will win at ODI World Cup

Also Read: ICC ODI Cricket World Cup 2023, Winners List from 1975 to 2023: A look back to the history of the ODI World Cup

Plenty of wounds are still to be healed for India, as the defeat in the 2003 final against Australia still feels fresh. It is only time to tell if the Aussies
will repeat history or if it will be India who will write history by winning their third ODI World Cup.
</item 5>

<item 6>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Damien Fleming took five wickets for Australia as Australia won the match by 16 runs.

1999, 1st Super, ICC World Cup, The Oval

The Australian dominance continued in this World Cup as well, as they defeated India by 77 runs. Australia posted a target of 283 runs in 50 overs courtesy of a
brilliant 83 of 99 balls by Mark Waugh.

India had an early batting collapse but was stabilised by a sensible 100 off 138 balls by Ajay Jadeja. Robin Singh also scored 75 runs off 94 balls. However,
India was bowled out within 205 runs in 48.2 overs. Glenn McGrath picked up three wickets for Australia, with Damien Fleming and Steve Waugh picking up two
each.

2003, Match 11, ICC World Cup, Centurion

This was India's biggest batting collapse in the history of the ODI World Cup.
</item 6>

<item 7>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Mohammad Azharuddin and Maninder Singh picked up three wickets for India.

1992, Match 12, Benson & Hedges World Cup, Brisbane

The game in which the rain spoiled not just the match but India's winning chances as they lost by just one run as revised target. Australia set a target of 237
runs in 50 overs, losing nine wickets in the process. Dean Jones scored 90 runs off 108 balls for Australia. Kapil Dev and Manoj Prabhakar picked up three
wickets each for India. In the second innings, rain interrupted play after 16.2 overs. The revised target was recalculated to 236 off 47 overs. India needed 5
runs off 4 balls. However, India was bowled out due to two run-outs on the very last ball. Mohammad Azharuddin scored a brilliant 93 runs off 102 balls for
India.
</item 7>

<item 8>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Australia batted first and posted a target of 261 runs courtesy of a 104-run knock of 118 balls by their captain, Ricky Ponting, with the loss of six wickets in
the process.

In the second innings, Sachin Tendulkar, Yuvraj Singh, and Gautam Gambhir scored three half-centuries as India changed down the target within 47.4 overs, losing
5 wickets in the process.

India went all the way to lift their second ODI World Cup trophy, defeating Sri Lanka in the finals.

2015, 2nd Semi-Final, ICC Cricket World Cup, Sydney

Australia got their revenge for the 2011 quarterfinals in this World Cup as they defeated India by 95 runs. Australia posted a target of 329 runs, losing seven
wickets in the process.
</item 8>

<item 9>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Also Read: IND vs AUS World Cup 2023 Final: Weather Forecast, Pitch Report at Narendra Modi Stadium Ahmedabad ahead of India vs Australia clash

This is the fourth time that India has qualified for the ODI World Cup final, whereas for Australia, it is their eighth time. India faced Australia a total of
13 times in the ODI World Cups, with the Aussies dominating with eight wins. However, India has won the last two matches, most recently in the league fixture of
the 2023 World Cup in Chennai.
</item 9>

<item 10>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Also Read: IND vs AUS ICC World Cup 2023 Awards Winners List: ICC Player of the Match, ICC Player of the Tournament, Golden Bat and Golden Ball

Here are all the details you need to know about India vs Australia head-to-head in the ODI World Cups—

1983, Match 11, Prudential World Cup, Nottingham

India met with Australia for the very first time in this World Cup and lost the match by 162 runs. Australia posted a target of 321 runs courtesy of a brilliant
110 runs off 131 balls by Trevor Chappell. Kapil Dev took a fifer in that innings. India crumbled within 158 runs, with Ken MacLeay picking up six wickets for
Australia.

1983, Match 23, Prudential World Cup, Chelmsford

India got their revenge in the very same World Cup, as they defeated the Australian side by 118 runs.
</item 10>

<item 11>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
India, one of the favourites to win the World Cup, were very much on the path to victory till Mohammad Azharuddin, who top-scored with 64 runs was at the
crease.

But with the fall of his wicket, the Indian lower order collapsed like a house of placards as India lost the match by 35 runs.

1996 Wills World Cup, against Sri Lanka

The 1996 Cricket World Cup is known for Sri Lanka's emergence as a cricketing power on the horizon of world cricket and the beginning of Sachin Tendulkar's
extraordinary dominance in batting history.

Playing in the first semi-final at the Eden Gardens in Kolkata on March 13, India were favourites again, and they raised their hopes when they managed to
restrict Sri Lanka to 251 for 8 in 50 overs despite Man-of-the-Match Aravinda de Silva's 66 and Roshan Mahanama's 58.
</item 11>

<item 12>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
For India, Ravindra Jadeja picked up three wickets, along with Kuldeep Yadav and Jasprit Bumrah picking up two each.

India was in a terrible position at the start of the second innings as both of the openers got out for a duck, and India lost three wickets for just two runs.

However, two brilliant and sensible innings by KL Rahul and Virat Kohli, where they scored 97 runs off 115 balls and 85 runs off 116 balls, took India to shore
as India won the match by six wickets.

Also Read: 2023 ICC World Cup: Virat Kohli vs Australia; know the ODI batting records and stats

Catch the latest stock market updates here. For all other news related to business, politics, tech, sports, and auto, visit Zeebiz.com.
</item 12>

<item 13>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
Also Read: IND vs NZ FREE Live Streaming: When and How to watch India vs New Zealand Cricket World Cup 2023 Semi-Final Match Live on Web, TV, mobile apps online

Also Read: AUS vs SA FREE Live Streaming: When and How to watch Australia vs South Africa Cricket World Cup 2023 Semi-Final Match Live on Web, TV, mobile apps
online

1983 Prudential Cup, against England

Having lost in the first round of the 1975 and 1979 World Cups, India were underdogs in the third World Cup, which was being held in England for the third
consecutive time.

However, in the World Cup, India wronged many of their critics, reaching semi-finals and playing against mighty hosts England in Manchester on June 22.

Skipper Kapil Dev struck three wickets while Roger Binny and Man-of-the-Match Mohinder Amarnath took two each as India restricted England to 213 all out in 60
overs.
</item 13>

<item 14>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Mohammad Azharuddin scored a brilliant 93 runs off 102 balls for India.

1996, Match 19, Wills World Cup, Mumbai

This match can be considered one of the most exciting matches played between these two sides. Australia batted first and posted a target of 259 runs in 50
overs, courtesy of a brilliant 126 runs off 135 balls by Mark Waugh. Venkatesh Prasad and Venkatapathy Raju picked up two wickets each for India.

India batted well courtesy of Sachin Tendulkar, who made a brilliant 90 runs off 84 balls, along with Sanjay Manjrekar, who scored 62 runs off 91 balls.
However, India was bowled out within 242 runs in 48 overs. Damien Fleming took five wickets for Australia as Australia won the match by 16 runs.
</item 14>

<item 15>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
India, winning the toss, chose to bat first but crumbled within 125 runs in 41.4 overs. Brett Lee and Jason Gillespie picked up three wickets each for
Australia.

Matthew Hayden and Adam Gilchrist gave Australia a fiery start in the second innings as they reached the target in 22.2 overs, losing just one wicket. Australia
won the match by nine wickets, with 166 balls remaining.

2003, Final, ICC World Cup, Johannesburg

A memory that is still fresh in the minds of many Indians is the final of the 2003 World Cup. India, winning the toss, chose to bowl first, which turned out to
be a big mistake as Australia posted a target of 360 runs in 50 overs. Australian captain Ricky Ponting played a brilliant knock of 140 runs in 121 balls, along
with Damien Martyn, who scored 88 runs in 84 balls.
</item 15>

<item 16>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
India were playing their sixth semi-finals at a place where they played their first World Cup semi-final in 1983, Manchester. However, with a different team-
New Zealand.

Indian bowlers raised hopes when they restricted New Zealand to 239 for 8 in 50 overs with Bhuvneshwar Kumar taking three wickets.

Ross Taylor 74 runs (90 balls) and skipper Kane Willamson 67 runs (95 balls) were the top scorers for New Zealand. But Kiwi Man-of-the-Match bowler Matt Henry
sent openers KL Rahul and Rohit Sharma back to the pavilion soon, followed by the dismissal of Dinesh Karthik in the 10th over of India's innings.

With the Indian top-order failing, Ravindra Jadeja (77 runs in 59 balls) and wicketkeeper MS Dhoni (50 runs in 72 balls) tried to steady the Indian ship.

But once they fell, it was all over for India as they lost the battle by 18 runs.
</item 16>

<item 17>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
IND vs AUS Head-to-Head Record in ODI World Cup: It feels like a call back from the past, as two decades ago, these two goliaths—India and Australia—of the
cricketing world faced each other in the final of the ICC Men's ODI World Cup in Johannesburg, South Africa.

Also Read: India vs Australia World Cup Final Free Live Streaming: When and how to watch ICC World Cup 2023 Final IND vs AUS match live on Mobile apps, tv,
laptop, online

Once again, we are at the same stage as the two-time World Champions India will be locking horns against the five-time World Champions Australia for the finale
of the ICC Men's ODI World Cup 2023 on Sunday, November 19, at the Narendra Modi Stadium in Ahmedabad.
</item 17>

<item 18>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
India fought well, courtesy of two well-made 70s by Krishnamachari Srikkanth and Navjot Singh Sidhu. Unfortunately, India was bowled out in 49.5 overs with 269
runs on the board. Craig McDermott took four wickets for Australia.

1987, Match 15, Reliance World Cup, Delhi

This is the second time India has met Australia in this World Cup, with India winning this one by 56 runs. India batting first set a target of 290 runs courtesy
of four half-centuries by Sunil Gavaskar, Navjot Singh Sidhu, Dilip Vengsarkar, and Mohammad Azharuddin. Australia was bowled out within 233 runs, with David
Boon scoring 62 off 59 balls. Mohammad Azharuddin and Maninder Singh picked up three wickets for India.
</item 18>

<item 19>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
India set a target of 248 runs after being bowled out in 55.5 overs. Yashpal Sharma scored 40 off 40 for India in that innings. Jeff Thompson and Rodney Hogg
picked up three wickets each for Australia.

Australia crumbled within 129 runs, with Roger Binny and Madan Lal picking up four wickets for India. India went on to win their first-ever ODI World Cup,
defeating the West Indies in the final.

1987, Match 3, Reliance World Cup, Chennai

This was the first time the World Cup was hosted outside of England. This was one of the closest matches that have been played between these two sides, as
Australia won the match by just one run. After batting first, Australia posted a target of 271 runs courtesy of a 110-run off-141-ball knock by Geoff Marsh.
</item 19>

<item 20>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Australia posted a target of 329 runs, losing seven wickets in the process. Steven Smith scored a brilliant 105 runs off 93 balls, with Aaron Finch supporting
the innings with an 81-run knock of 116 balls. Umesh Yadav picked up four wickets for India. India crumbled within 233 runs in 46.5 overs. MS Dhoni was the
highest scorer for the Indian side in that match, with 65 runs off 65 balls.

James Faulkner picked up three wickets for Australia, with Mitchell Johnson and Mitchell Stark taking two wickets each.

Australia went all the way to lift their fifth ODI World Cup trophy, defeating New Zealand in the final.

2019, Match 14, ICC Cricket World Cup, The Oval

India took their revenge in this World Cup as they annihilated the Australian bowlers by posting a target of 353 runs in 50 overs.
</item 20>
=== END ITEM id=924bc817dc85bed6 ===
