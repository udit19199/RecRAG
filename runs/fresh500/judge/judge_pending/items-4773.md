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

=== ITEM id=0d9b06ded3d31d9d ===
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
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
They now share two daughters, Jordan, 10, and Peyton, eight.

Adnan Ghalib: 2007 to 2008

Spears met British paparazzo Adnan Ghalib in 2007, shortly after she decided to shave her hair off in front of approximately 70 photographers. They only dated
for about a year, as the relationship ended in 2008.

In the 2021 Netflix documentary, Britney vs Spears, Ghalib spoke candidly about the romance, claiming: “It was a very simple, very easy relationship, you know?
But between her fans and everybody else, it was like I was the bad guy.”

The former couple split in 2008 after Ghalib reportedly pulled a pregnancy test-buying stunt for publicity. In 2009, Jamie Spears filed a restraining order
against Ghalib, which ordered the photographer to stay away from the singer and her family until 2012.
</item 1>

<item 2>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
LIKE WHAT YOU’RE READING? CLICK HERE FOR MORE ENTERTAINMENT NEWS

They reportedly haven't seen each other since early last year.

Dean Cain

Dean Cain has one child, a son named Christopher, 23, with ex-girlfriend Samantha Torres. The couple broke up when their child was still a toddler, and after a
bitter court battle that lasted for 18 months, they agreed to split custody in 2003.

In 2011, Cain was given sole custody, which he maintained until Christopher became an adult.

CLICK HERE TO SIGN UP FOR OUR ENTERTAINMENT NEWSLETTER

In 2014, the actor told People, "Stability-wise this is what’s best for him." Cain and Torrres agreed to the arrangement so that their son could be brought up
in one home.

He admitted it can be "difficult" to juggle everything, but said, "I’ve learned to make the decisions that put him first."
</item 2>

<item 3>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Jacquelyn has been on the ground at the Southern District of New York courthouse, listening in to the trial in the same room as Bankman-Fried, so there was lots
to talk about.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Inside the SBF trial: Rebecca and Jacquelyn report on the second day of the SBF and FTX trial. The prosecution painted Bankman-Fried as someone who knowingly
committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud
or steal and basically got in over his head.
</item 3>

<item 4>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
In the couple’s initial divorce settlement, which was finalised in July 2007, they were granted joint legal and physical custody over their two children.

Singer Britney Spears with ex-husband Kevin Federline in 2006 (Getty Images)

Spears suffered a mental breakdown in 2008 and was placed on a 5150 psychiatric hold, leaving Federline to retain sole custody of their boys. In February of
that year, Spears entered into a conservatorship with her father Jamie Spears, who took complete control over her assets.

Since Spears and Federline’s divorce, it seemed the two were amicably co-parenting their sons when they were seen supporting their boys at their soccer and
football games. Federline moved on to his now wife Victoria Prince. The two share daughters Jordan Kay, 12, and Peyton Marie, nine.

In 2018, things took a turn when Federline requested an increase of $20,000 a month more child support payments from Spears.
</item 4>

<item 5>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
Spears went on to file for divorce from Federline in November 2006, citing “irreconcilable differences” as the reason for their split. In the couple’s initial
divorce settlement, they were granted joint legal and physical custody over their two children. While it appeared they were on good terms after their
separation, things took a turn in 2018 when Federline requested an increase of $20,000 a month more child support payments from Spears.

After months of court discussions, Federline rejected Spears’s child support proposal and instead doubled his request to $40k a month. A settlement was finally
reached between the two parties in September 2018, with Spears increasing her child support payments to Federline from $20,000 to $35,000 a month.

Federline has since moved on from the relationship, as he married volleyball player Victoria Prince in 2013. They now share two daughters, Jordan, 10, and
Peyton, eight.
</item 5>

<item 6>
Truth Behind Jake Paul Dating Dillon Danis’ Ex-girlfriend: Did MMA Star Break Up With Savannah Montano? (Essentially Sports, 2023-10-07T21:14:09+00:00)
Instead, he ended up taking the fight against the former Olympic MMA artist, Ben Askren in 2021. He again won the fight by a knockout, while many fans still
thought that Danis was smart to not respond to the Youtuber-turned-boxer. Still, Paul tried his best to involve Montano in their non-existent tussle.

via Getty TAMPA, FLORIDA – DECEMBER 18: Jake Paul fights Tyron Woddley during a rematch of an eight-round cruiserweight bout at the Amalie Arena on December 18,
2021 in Tampa, Florida. (Photo by Mike Ehrmann/Getty Images)

Besides the Instagram Stories, Jake Paul also told TMZ, about the entanglement with Savannah Montano. He said, “Dillon, I know you’re watching this … Just
remember you’re still a bitch and I hooked up with your girlfriend. Savannah, how you doing? What’s good?”
</item 6>

<item 7>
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
</item 7>

<item 8>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
It’s difficult to extrapolate from the 2015 and 2020 numbers to today’s (which, as we have seen from the evidence presented here, will almost certainly not be
the whole story), but Bonta noted that the large figures are presented for impact, not as legal justification.

“The basic premise remains that their social media platforms are used by millions of children under 13. Whether it’s 30 percent, or 20 or 10 percent… any child,
it’s illegal,” he said. “If they were doing it at any time, it violated the law at that time. And we are not confident that they have changed their ways.”

An internal presentation called “2017 Teens Strategic Focus” appears to specifically target kids under 13, noting that children use tablets as early as 3 or 4,
and “Social identity is an Unmet need Ages 5-11.”
</item 8>

<item 9>
Truth Behind Jake Paul Dating Dillon Danis’ Ex-girlfriend: Did MMA Star Break Up With Savannah Montano? (Essentially Sports, 2023-10-07T21:14:09+00:00)
They haven’t made any claims of breakup and have been silent about their relationship with each other. The only things that have changed are Savannah’s
Instagram feed. She has stopped posting pictures with Danis, which were quite prevalent back in 2020. Also, another thing that hints towards their breakup is
Danis’s first press conference for the Logan Paul fight.

ADVERTISEMENT Article continues below this ad

During the fight, Logan Paul brought up the topic of Montano, when Danis pointedly mentioned their breakup. Paul said, “Yo you’ve been so salty ever since
Savannah rejected your a** to go hook up with real athletes. You don’t gotta take that s**t out on me because my brother hooked up with your ex.” Danis scoffed
at Maverick’s claim and clapped back, “At least I got rid of the sl*t, you’re marrying one.”
</item 9>

<item 10>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
“The amount of media and content that we consume, political and cultural, where people get their information … It’s getting more and more intertwined,” Henry
said. “To be effective ideologically, when it comes to campaigns and these wins that we want, we have to understand how these ecosystems work, and be
strategically using them or else we risk being left behind.”

Engaging with voters online requires more than just working with popular creators. In Ramaswamy’s case, an endorsement from Jake Paul only drove animosity from
TikTok viewers. While his older brother, Logan Paul, has made the occasional social commentary on his podcast, the younger Paul has rarely engaged with politics
or social issues. Jake Paul is generally disliked online for the running list of allegations against him, including sexual assault accusations.

The Paul brothers have a reputation of promoting anyone and anything for a paycheck, and when Jake Paul posted a political endorsement out of the blue, viewers
immediately questioned how much Ramaswamy paid him.
</item 10>

<item 11>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
This law created very specific restrictions around young folks online, limiting data collection and requiring things like parental consent for various actions,
but a lot of tech companies seem to consider it more suggestion than requirement.

You know it is bad news for the company when they request pages and pages of redactions:

This recently happened with Amazon as well, and it turned out they were trying to hide the existence of a price-hiking algorithm that skimmed billions from
consumers. But it’s much worse when you’re redacting COPPA complaints.

“We’re very bullish and confident in our COPPA allegations. Meta is knowingly taking steps that harm children, and lying about it,” AG Bonta told TechCrunch in
an interview. “In the unredacted complaint we see that Meta knows that its social media platforms are used by millions of kids under 13, and they unlawfully
collect their personal info. It shows that common practice where Meta says one thing in its public-facing comments to Congress and other regulators, while
internally it says something else.”
</item 11>

<item 12>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
The singer made a powerful testimony at her conservatorship hearing that June, where she spoke out for the first time about her experience, calling for those
involved to be “put in jail”. Following the testimony, Federline expressed his support for the singer, saying he “only hopes the best for her because when the
best for her is achieved, it’s the best for their kids.”

“The best thing would be for their mom to be healthy and happy,” his lawyer said in a statement at the time. “And if either of those things aren’t true, it
doesn’t provide for the best setting for custody to be exercised.”

Britney Spears poses with her sons Jayden James and Preston at Dodger Stadium in 2013 (Getty Images)

In June 2022, Spears married her longtime boyfriend Sam Asghari during an intimate ceremony at their Los Angeles home, just one month after the singer revealed
she suffered a miscarriage.
</item 12>

<item 13>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
They welcomed two sons together, Preston and Jayden, before divorcing in 2007. At the time of the divorce, they split custody, but a few months later, Federline
would receive sole physical custody because of what a judge called Spears' "habitual, frequent and continuous use of controlled substances and alcohol."

In 2008, when Spears began experiencing trouble with her mental health, Federline was awarded sole legal custody as well. Spears was given visitation rights. In
her recently released memoir, "The Woman in Me," she claimed that she agreed to her conservatorship for her kids.

"Because I played by the rules, I was reunited with my boys," Spears explained.

She eventually gained more custody, though Federline has remained the kids' primary caregiver. They have lived with him since the divorce. Earlier this year,
they moved to Hawaii with Spears' approval.

After years of getting along, some tension began to show in 2022.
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
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
At the time, her representative also confirmed to People: “Yes, she’s single.”

The news of the breakup came asTMZ alleged that Lucado had cheated on Spears, with claims that her father had purchased a video of the infidelity incident. The
publication later alleged that Lucado denied the cheating allegations, with claims that he was seeing the other woman while he and Spears were broken up.

Despite their seemingly rocky history, Lucado showed his support for his ex in a 2016 interview with theNew York Times about her conservatorship. Speaking to
the publication, he said: “If anyone knew the real Britney, they would know that she would rather be remembered for being the great mother she is rather than
the artist she is.”

The publication also noted that Lucado denied the infidelity claims from Spears’ father, before he added: “And if anyone could see her interactions with her
kids, they would know that there is no need for a conservatorship over Britney’s personal life.”
</item 15>

<item 16>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
After years of getting along, some tension began to show in 2022. Spears and Federline both shared negative posts on social media about the other, which they
both deleted. Soon after, Preston and Jayden did a rare interview with ITV to discuss the situation.

While Jayden clarified that there was "no hate" involved towards anyone, he said that "it will take a lot of time and effort" to fix their relationship with
their mother. He clarified, "I 100% think this can be fixed. It's just going to take a lot of time and effort. I just want her to get better mentally. When she
gets better, I really want to see her again."

In a message directly to Spears, he said, "I love you a lot, I hope for the best for you. Maybe one day we can sit down like this and talk again."

LIKE WHAT YOU’RE READING?
</item 16>

<item 17>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
In this way, Meta goes through great lengths to avoid meaningfully complying with COPPA, looking for loopholes to excuse its knowledge of users under the age of
13 and maintain their presence on the Platform.

The other complaints in the lengthy lawsuit have softer edges, such as the argument that use of the platforms contributes to poor body image and that Meta has
failed to take appropriate measures. That’s arguably not as actionable. But the COPPA stuff is far more cut and dry.

“We have evidence that parents are sending notes to them about their kids being on their platform, and they’re not getting any action. I mean, what more should
you need? It shouldn’t even have to get to that point,” Bonta said.

“These social media platforms can do anything they want,” he continued. “They can be operated by a different algorithm, they can have plastic surgery filters or
not have them, they can give you alerts in the middle of the night or during school, or not.
</item 17>

<item 18>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
The platform addressed the incident in a public post earlier this week, affirming that community and public safety “cannot be compromised” in content creation.

“We’re continuously learning where this balance sits and are making changes daily,” the post continued. “We appreciate our community for the continuous
feedback, both the good & the bad. We’ll keep you updated on upcoming changes to community guidelines and subsequent enforcement measures.”

Kick did not respond to TechCrunch’s request for comment. In a statement to 404 Media, the company said that they “continuously review and refine” its policies,
but may not disclose specific details “for privacy and confidentiality reasons.”

“We aim to maintain a fair and consistent approach to content moderation while respecting the privacy of our users and employees,” the statement said.

The company also removed Denino from the front page and featured category, which Bree, another Kick streamer, described as a “start.” Returning to Twitch isn’t
an option for her, she said, because of the harassment she faced on the platform.
</item 18>

<item 19>
YouTube demonetizes popular content creator SSSniperwolf after doxxing accusations (Polygon, 2023-10-25T18:18:06+00:00)
The debate over “reaction” content on YouTube has been brewing for years, but a recent incident between two creators has refueled the urgency of the
conversation.

The debate centers on Alia “SSSniperwolf” Shelesh, a YouTuber with over 34 million subscribers, and Jack “Jacksfilms” Douglass, a YouTuber with 4.9 million
subscribers. The two have been feuding online over the past year, but it came to a head this weekend, as Douglass said that Shelesh showed up to his home and
filmed the outside of his residence on Saturday. Shelesh shared a video of the incident as an Instagram story, saying “let’s talk like adults,” according to a
report from NBC News. On Oct. 20, YouTube said that Shelesh’s account would be temporarily demonetized.

What led to this confrontation, and why did it ignite such a firestorm of controversy online?

What is ‘reaction content’ and why is it so controversial?
</item 19>

<item 20>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
He later issued an apology to Spears on Instagram, writing: “I’ve seen the messages, tags, comments, and concerns and I want to respond. I am deeply sorry for
the times in my life where my actions contributed to the problem, where I spoke out of turn, or did not speak up for what was right. I understand that I fell
short in these moments and in many others and benefited from a system that condones misogyny and racism.”

In June 2021, he also shared his support for Spears after she testified publicly in a bid to end her conservatorship, which was controlled by her father, Jamie
Spears. In a Los Angeles court hearing at the time, Spears alleged that she had been forced to take lithium against her will. She also claimed that the team
managing her conservatorship had prevented her from having another baby by refusing to remove her IUD.

“After what we saw today, we should all be supporting Britney at this time.
</item 20>

<item 21>
Sam Bankman-Fried didn’t ask where the $8 billion went (The Verge, 2023-10-31T19:52:07+00:00)
He did. But — I did hear these words uttered aloud in a court of law this morning, I am not creative enough to make this kind of thing up — his employees told
him “they were busy and I should stop asking questions because it was distracting.”

Yedidia — Bankman-Fried’s college friend, Bahamas roommate, and employee at FTX — had testified that he’d asked Bankman-Fried about the $8 billion hole on a
padel tennis court in their luxury complex in June or July. Today, in testimony, Bankman-Fried seemed to be trying to deny that conversation had ever taken
place. It was not until Judge Lewis Kaplan intervened to ask if Bankman-Fried had ever been told by Yedidia about that money, in words or in substance, that
Bankman-Fried admitted he’d been told.
</item 21>

<item 22>
YouTube demonetizes popular content creator SSSniperwolf after doxxing accusations (Polygon, 2023-10-25T18:18:06+00:00)
The SSSniperwolf doxxing accusations

On Oct. 13, Shelesh posted an Instagram story with the text, “Should I go visit @Jacksfilms? He lives 5 mins away from my shoot.” She proceeded to add more
posts to her story throughout the night, which included a photo of the outside of Douglass’ house and the caption “Let’s talk like adults.”

Douglass was livestreaming on Twitch when Shelesh posted these images to her Instagram story, and he disconnected and posted the following tweet on Oct. 13:
“Sssniperwolf just doxxed me on her IG. Creepy, gross, violating,” wrote Douglass, alongside a screenshot of Shelesh’s Instagram story. “What you do is
disgusting. You steal content AND stalk youtubers. @YouTube demonetize this dangerous ‘creator’ or just get her off your platform. She posted an IG story right
outside our home and deleted it.”
</item 22>

<item 23>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
And these actions reportedly don’t cross between platforms, meaning an Instagram account being disabled doesn’t flag associated or linked Facebook or other
accounts.

Zuckerberg testified to Congress in March of 2021 that “if we detect someone might be under the age of 13, even if they lied, we kick them off.” (And “they lie
about it a TON,” one research director said in another quote.) But documents from the next month cited by the lawsuit indicate that “Age verification (for under
13) has a big backlog and demand is outpacing supply” due to a “lack of [staffing] capacity.” How big a backlog? At times, the lawsuit alleges, on the order of
millions of accounts.

A potential smoking gun is found in a series of anecdotes from Meta researchers delicately avoiding the possibility of inadvertently confirming an under-13
cohort in their work.

One wrote in 2018: “We just want to make sure to be sensitive about a couple of Instagram-specific items.
</item 23>

<item 24>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
She claimed X was seeing 500 million posts per day on the platform. So who’s right? Beats us.

Former NSA director’s startup shutters: IronNet, a once-promising cybersecurity startup founded by a former NSA director, has shuttered and laid off its
remaining staff following its collapse. The Virginia-based IronNet was founded in 2014 by retired four-star general Keith Alexander and had raised more than
$400 million in funding. But IronNet failed to gain traction after going public in August 2021, and its stock price continued to steeply decline in the wake of
an initial spike.

Audio

On the hunt for a new podcast to listen to while you work out, do the dishes or rake the leaves (now that fall’s arrived)? Look no further than TechCrunch’s
roster, which covers the world of startups, the blockchain and more.
</item 24>

<item 25>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

It may be over a decade since Britney Spears and Kevin Federline ended their marriage, but the former couple continue to have their ups and downs when it comes
to co-parenting their two teenage sons, Sean Preston and Jayden.

Ahead of the release of the pop star’s memoir, The Woman in Me, which is due for release on 24 October, fans are anticipating Spears will share new details
about her relationship with her second husband, Federline.
</item 25>

<item 26>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
Spears has previously been open about her co-parenting struggles with Federline. Last year, he claimed their children were keeping their distance from Spears,
who was embracing her newfound freedom following the end of her 13-year long conservatorship by posting several nude images on social media.

From marriage to divorce to co-parenting, here is a complete timeline of the drama between Britney Spears and Kevin Federline.

The “Toxic” singer and the former backup dancer began their whirlwind romance back in 2004, when Federline worked as a backup dancer for Justin Timberlake.
Federline recalled his first meeting with Spears to People back in 2008.

“I met her at a club in Hollywood, Joseph’s. Our eyes met and that was it. We just hit it off right away,” he said. “I learned real fast how much of a whirlwind
the press and everything was.”
</item 26>

<item 27>
Charlie Sheen says he is largely raising 14-year-old twins Bob and Max alone while their mother, Brooke Mueller, addresses personal issues; he calls the boys
smart and funny but worries about their screen use. After past addiction and custody difficulties, he is focusing on fatherhood and a TV return. The article
also profiles John Travolta and Liam Neeson raising children after their wives’ deaths, Kevin Federline as the primary caregiver of Britney Spears’s sons, and
Dean Cain, who chose sole
</item 27>

<item 28>
Truth Behind Jake Paul Dating Dillon Danis’ Ex-girlfriend: Did MMA Star Break Up With Savannah Montano? (Essentially Sports, 2023-10-07T21:14:09+00:00)
Dillon Danis has been going back and forth with the Paul family long before his upcoming fight against Logan Paul, scheduled for October 14th. At the moment,
Danis is preparing hard for his Misfits contest, as he’s tried to get in the head of his opponent leading up to the bout. As a result, Danis has garnered over a
million followers on X. ‘El Jefe’ has been trying to dig up the past relationships of Logan Paul’s fiancée, Nina Agdal, as a way to create turmoil in Paul’s
mindset during the fight.

America’s Favorite Video Today

However, this beef was first started by Logan Paul’s younger brother, Jake Paul. He called out Danis on his Instagram story in 2020, by taking a hit at his
rumored ex-girlfriend, Savannah Montano. So Danis’s target at Agdal could have a revenge angle that many didn’t know about.
</item 28>

<item 29>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
The interactions with the sex worker took place in a living room, while Denino and fellow streamer Sam Pepper hid in an adjacent bedroom. The stream shows
another man, named Andy, paying the sex worker $500 and asking for her consent to film. When the encounter became physical, Denino and Pepper made noises behind
the door, which startled the woman. She tried to leave after receiving a text about the people in the other room, but Andy stopped her. When Andy reminded her
that he had already paid her, she said the encounter was “creepy.”

“Why is it creepy?” Andy said. “It’s you and me and no one else.”

In a post days later, Denino disputed claims of a “hidden camera” and alleged that the interaction was legal. Denino streamed from Brisbane, Australia, where
sex work is legal in licensed brothels or if a sex worker is working in private and alone.
</item 29>

<item 30>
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
</item 30>

<item 31>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
Before Rogier launched MasterClass, he worked as a VC, and — through his connections — he received a $500,000 seed round before he even had an idea for a
company.

And on Chain Reaction, Jacquelyn interviewed David Pakman, managing partner and head of venture investments at CoinFund. Before CoinFund, David spent 14 years
at the venture capital firm Venrock. He also led the Series A and B rounds at Dollar Shave Club, which was acquired by Unilever for $1 billion. And, in 1991,
David co-created Apple Music when he was part of Apple’s system software product marketing group.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
</item 31>

<item 32>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“Whether he realises it or not, Mr Federline has not only violated the privacy and dignity of the mother of his children, he has undermined his own children,
whose privacy he should protect,” the statement read. “Putting aside his ITV interview, Mr Federline’s ill-advised decision to post an old video of his 11 and
12-year-old children was cruel, bottom of the barrel stuff. It was abhorrent.”

“In addition to demeaning himself and violating societal norms, he has now also created various legal issues for himself, including, but not limited to,
implicating cyber-harassment and cyber-bullying statutes, among other things.”

The Woman in Me hits shelves in the US and UK on 24 October.
</item 32>

<item 33>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
“After what we saw today, we should all be supporting Britney at this time. Regardless of our past, good and bad, and no matter how long ago it was,” Timberlake
wrote on X, formerly known as Twitter. “What’s happening to her is just not right. No woman should ever be restricted from making decisions about her own body.”

Wade Robson: 2001 to 2002

Shortly after her breakup from Timberlake, Spears was rumoured to be dating Wade Robson, a dancer and choreographer who appeared in the music video for her 2009
tune, “(You Drive Me) Crazy”. However, neither Spears nor Robson confirmed these rumours.

Colin Farrell: 2003

(Getty Images)

Back in 2003, Farrell and Spears made headlines when they were spotted holding hands at the premiere of The Recruit, sparking speculation that they were dating.
</item 33>

<item 34>
Truth Behind Jake Paul Dating Dillon Danis’ Ex-girlfriend: Did MMA Star Break Up With Savannah Montano? (Essentially Sports, 2023-10-07T21:14:09+00:00)
At the time, the name that popped up the most was 2-0 Dillon Danis. So, when he shared the screenshot of the FaceTime with Danis’s ex-girlfriend, the fans
started drawing connections.

Paul somehow found the model’s number and sent her a FaceTime request. Many started to believe that Montano was having an affair and cheating on her
then-boyfriend Danis. Paul posted two stories. In the first one, he wrote, “Aye [Dillon Danis], come get your girl back.” And then in the second one, he took
another hit at the fighter by writing, “Can’t wait to see you soon.” So this begs the question, is it true? Was Paul actually involved in an affair with
Savannah Montano?

Did Jake Paul and Savannah Montano hook up?

This callout didn’t help much, as Jake Paul never could finalize his fight with Dillon Danis.
</item 34>

<item 35>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream With little moderation, many question if Kick is safe. Others can't afford to
stop streaming.

Streamers are leaving Kick en masse in protest of the platform’s lack of safety guidelines, after a prominent creator streamed an encounter with a sex worker
without informing her that there were other people present. She was briefly prevented from leaving after she expressed discomfort, while Kick’s CEO posted
laughing emotes in the stream chat.

“It sucks to see a platform stand behind someone who clearly doesn’t respect sex workers or their safety,” Rachel, a streamer known as TheFoodieWaifu, told
TechCrunch. “This was a job for her and to them a game. This woman clearly was afraid and was just trying to work and be safe.”

Paul Denino, a creator also known as Ice Poseidon, streamed the encounter on September 21.
</item 35>

<item 36>
From Justin Timberlake to Sam Asghari: A timeline of Britney Spears’ relationships (The Independent - Life and Style, 2023-10-18T03:46:39+00:00)
Jason Trawick: 2009 to 2013

(Getty Images)

Spears and Jason Trawick, a Hollywood agent who worked at WME, started dating in 2009 before getting engaged in December 2011. However, they called off their
engagement in January 2013 and announced they were going their separate ways.

"Jason and I have decided to call off our engagement. I’ll always adore him and we will remain great friends," Spears said in a statement sent by her
representative to ABC News.

Trawick also issued a statement at the time, saying: “As this chapter ends for us a new one begins. I love and cherish her and her boys and we will be close
forever."

David Lucado: 2013 to 2014

Two months after ending her engagement with Trawick, Spears started dating David Lucado, who worked at a legal firm. In August 2014, Spears announced their
split, tweeting: “Ahhhh the single life!”
</item 36>

<item 37>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
The recording was later sent to Drappi, who sent it to the government. Joseph Bankman, the defendant’s father and a senior advisor to FTX’s philanthropic arm,
wasn’t in the room for the recording. Barbara Fried looked unhappy, rubbing her left temple as though she had a tremendous headache.

And in a small miracle of pacing, the government got Zac Prince, the founder and former CEO of crypto lender BlockFi, on the stand just long enough to blame
FTX’s bankruptcy for BlockFi’s subsequent bankruptcy before we broke for the day.

I’ve been asked by some people why the reporting coming out of the trial seems so skewed toward the prosecution. There’s an answer for this: the prosecution has
put together a strong, comprehensive indictment of Bankman-Fried’s behavior at FTX and Alameda. The defense, so far, has managed to do almost nothing in
response.
</item 37>

<item 38>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
A newly unredacted version of the multi-state lawsuit against Meta alleges a troubling pattern of deception and minimization in how the company handles kids
under 13 on its platforms. Internal documents appear to show that the company’s approach to this ostensibly forbidden demographic is far more laissez-faire than
it has publicly claimed.

The lawsuit, filed last month, alleges a wide spread of damaging practices at the company relating to the health and well-being of younger people using it. From
body image to bullying, privacy invasion to engagement maximization, all the purported evils of social media are laid at Meta’s door — perhaps rightly, but it
also gives the appearance of a lack of focus.

In one respect at least, however, the documentation obtained by the attorneys general of 42 states is quite specific, “and it is damning,” as AG Rob Bonta of
California put it. That is in paragraphs 642 through 835, which mostly document violations of the Children’s Online Privacy Protection Act, or COPPA.
</item 38>

<item 39>
Kick streamers consider leaving over CEO’s comments in a sex worker ‘prank’ stream (TechCrunch, 2023-09-30T00:13:12+00:00)
“I understand consent was in fact given by the woman on stream, but the premise alone was bad enough for a site seemingly focused on gaming/creative content,”
he said over DM.

He is one of many streamers who vowed to leave the platform in the aftermath of the incident.

In a thread announcing his departure, he apologized for his association with the platform, and told TechCrunch that he thought it would get better.

Bob acknowledged that the platform has had a string of controversies in its short existence — most recently, an offensive fake interview between white
supremacist sympathizer Adin Ross, accused sex trafficker Andrew Tate and a Kim Jong Un impersonator — and that seeing Craven laughing at the sex worker was
“more than enough to stamp out any hope that the platform intends to improve any of its policies.”

Rachel, who also makes cooking videos on YouTube, also decided to leave Kick despite the opportunities it gave her as a smaller creator.
</item 39>

<item 40>
Britney Spears’ high-profile romances included Justin Timberlake (1998–2002), brief rumours involving Wade Robson and Colin Farrell, and a 55-hour 2004 marriage
to Jason Alexander. She married Kevin Federline in 2004; they had sons Sean and Jayden, divorced in 2006, and later disputed custody and child support. Other
relationships included Adnan Ghalib, Jason Trawick (engaged), David Lucado and Charlie Ebersol.
</item 40>

<item 41>
Truth Behind Jake Paul Dating Dillon Danis’ Ex-girlfriend: Did MMA Star Break Up With Savannah Montano? (Essentially Sports, 2023-10-07T21:14:09+00:00)
Savannah, how you doing? What’s good?” However, Montano completely denied any relation with the Influencer boxer whatsoever. She responded to Paul’s stories
through a video and gave her side of the story.

She said, “I’m dead confused at some of you guys going, ‘Oh, but why did you answer his call?’ As if I have his f**king number saved in my phone! It was
literally a random number. You can literally see in the video, I’m like, ‘Who is this?’” So she denied the accusations of hooking up with Paul and even felt
disgusted by the speculations.

However, her current relationship status is unknown. Even three years later, many followers are still not convinced about her breakup with Dillon Danis.

Dillon Danis and Savannah Montano breakup reality

As of now, it’s not completely clear whether the couple is still together or not.
</item 41>

<item 42>
The Age’s tests found TikTok’s pixel could capture names, emails and phone numbers entered on Australian websites—sometimes before users consented—unlike Google
and Meta pixels, which sent such details only after consent. TikTok denies breaking privacy laws, describing the pixel as an optional industry advertising tool.
Beyond Blue removed it; Civic Data urged clients to do likewise. Senator James Paterson called for an urgent investigation, while the privacy commissioner said
it would consider the allegations. Experts warned data could link activity
</item 42>

<item 43>
Kick streamers threatened to leave after Ice Poseidon’s September 21 livestream showed a sex worker startled by hidden streamers, trying to leave, and being
told she had been paid; CEO Eddie Craven posted laughing emotes. Poseidon said the encounter was legal and she consented to filming, but critics said she hadn’t
agreed to the prank. Kick removed him from promotional placement and promised policy reviews, but did not ban him. Some creators quit over safety and weak
moderation; others stay
</item 43>

<item 44>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
“I learned real fast how much of a whirlwind the press and everything was.”

After just three months of dating, the two tied the knot in September 2004 during a surprise wedding ceremony in Studio City, California. Federline was 26 years
old at the time, while Spears was just 22. Earlier that year, Spears was also married to her childhood friend Jason Alexander, but their marriage was annulled
after just 55 hours.

The former couple welcomed their first child, son Sean Preston, weeks before their one-year wedding anniversary, and their second son Jayden James in 2006. At
the time, Federline was already a parent to his daughter Kori Madison, now 21, and son Kaleb Michael, 19, with ex fiancée Shar Jackson.

Just eight weeks after the birth of their second child, Spears filed for divorce from Federline in November 2006, citing “irreconcilable differences”.
</item 44>

<item 45>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
After months of court discussions, Federline rejected Spears’s child support proposal and instead doubled his request to $40k a month. A settlement was finally
reached between the two parties in September 2018, with Spears increasing her child support payments to Federline from $20,000 to $35,000 a month.

Amid her father’s health crisis and ongoing emotional distress, Spears voluntarily checked into a mental health treatment facility in 2019. After hearing the
news, Federline’s attorney Mark Kaplan told Entertainment Tonight: “Kevin commends Britney for recognising that she needs to take a step back and that she is
taking the reasonable steps to dealing with her situation in a responsible way. He wishes everyone well.” That same year, Federline was granted 70 percent
custodial rights and Spears 30 per cent.

After years with her father in control of her finances and personal life, Spears was finally granted freedom from her conservatorship in November 2021.
</item 45>

<item 46>
YouTube demonetizes popular content creator SSSniperwolf after doxxing accusations (Polygon, 2023-10-25T18:18:06+00:00)
She posted an IG story right outside our home and deleted it.”

As Douglass’ fans waited for YouTube to respond, they scoured Shelesh’s content, looking for potential additional rule violations. Shelesh also posted updates
making light of the situation, including a since-deleted photo of her and her sister with the caption “We show up to ur house wyd??” and a post over Douglass’
tweet, captioned: “This creep has been harassing me for months then plays victim saying I threatened him when I just wanted to talk to him. I have no ill
intentions. It’s so sad when people have to constantly create drama to pay their bills.”

The incident inspired a series of videos and posts from influencers and commentary channels, with public opinion largely being in favor of Douglass. Of course,
the situation also inspired a fair few shitposts and memes — some of which were aimed at YouTube, encouraging the platform to respond.

Polygon reached out to Douglass, Shelesh, and YouTube and will update this story when we hear back.
</item 46>

<item 47>
Britney Spears and Kevin Federline: A complete timeline of their relationship (The Independent - Life and Style, 2023-10-20T15:02:26+00:00)
While celebrities like Madonna, Paris Hilton, and Selena Gomez attended the festivities, Spears’ close family – her mother Lynne, father Jamie, sister
Jamie-Lynn, and her two sons – were not present at the nuptials.

Although their marriage last only 14 months, with Asghari filing for divorce in August this year, the actor and former dancer was previously praised by fans
over his continuing support for Spears amid her conservatorship and custody battle.

In August 2022, Federline claimed during an interview with ITV that their teenage sons found it “tough” seeing their mother sharing nude photos online, saying:
“I can’t imagine how it feels to be a teenager having to go to high school.”

Spears hit back at her ex-husband in a statement shared to her Instagram Stories responding to Federline’s “hurtful” comments.
</item 47>

<item 48>
EU commissioner sidesteps MEPs’ questions about CSAM microtargeting (TechCrunch, 2023-10-25T21:02:44+00:00)
In a blog post ahead of today’s hearing — which deploys a crisis-PR-esque headline claim of “setting the record straight” — she criticized the article as “a
series of insinuations looking for a home”; claiming it paired an outline of “a selection of meetings I had, of events I attended, or conferences I addressed”
with “a conspiratorial tone” in an attempt “to create the impression of financial influence where there is none”.

Fotiadis was asked by the LIBE committee about the accusation that the journalists had, essentially, been spreading disinformation — and specifically whether he
believed Johansson and the Commission’s response to it amounted to a restriction on media freedom. He responded by saying he did not think that was the case.
But went on to express surprise at how the Commission had reacted to the scrutiny — to its instinct to deploy “spin-doctor” tactics to try to discredit the
article, rather than engaging with the substance of the concerns being raised.
</item 48>

<item 49>
Charlie Sheen is 'single dad' to twins, follows John Travolta, Liam Neeson raising kids solo (FOX News - Entertainment, 2023-12-17T10:00:59+00:00)
You just get this profound feeling of instability." He stopped drinking altogether in 2013.

Micheál and Daniel, now 28 and 27, are both actors. Micheál took on his mother's surname of Richardson, something Neeson said was "the right thing" to do.

"I think it was a lovely homage, a nice gesture and he's, you know, he's not saddled with my last name which, I have a certain celebrity status I guess," Neeson
told Andy Cohen in 2020. "I'd hate for him to be constantly asked, 'Oh, are you Liam Neeson's son?' So, it was a lovely gesture. Natasha's family, mother and
sisters, were very touched by it, as indeed I was, too."

Kevin Federline

Kevin Federline met Britney Spears in 2004 at a nightclub, and months later they were married.
</item 49>

<item 50>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
They choose to do things that maximize the frequency of use of that platform by children, and the duration of that use. They could end all this today if they
wanted, they could easily keep those under 13 from accessing their platform. But they’re not.”

You can read the mostly unredacted complaint here.

(This story has been updated with a comment from Meta.)
</item 50>
=== END ITEM id=0d9b06ded3d31d9d ===

=== ITEM id=d784c793e8af3cf8 ===
Gold sentences and facts:
Sentence 0: The second week of the trial’s standout testimony came from Alameda Research’s former CEO Caroline Ellison, who claimed she took $14 billion from customers to repay debts to lenders, using them as a line of credit under the instruction of SBF.
  Fact 0.0: The second week of the trial's standout testimony came from Alameda Research's former CEO Caroline Ellison
  Fact 0.1: Caroline Ellison claimed she took $14 billion from customers to repay debts to lenders
  Fact 0.2: Caroline Ellison claimed Alameda Research used customers as a line of credit under the instruction of SBF
Sentence 1: He was the richest person in the world under 30 [and] he was going to spend it to save humanity from extinction,” he said.
  Fact 1.0: Bankman-Fried was the richest person in the world under 30
  Fact 1.1: Bankman-Fried said he was going to spend his wealth to save humanity from extinction
Sentence 2: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence, while the defense countered that the FTX founder acted in good faith, never meant to commit fraud or steal and basically got in over his head.
  Fact 2.0: The prosecution painted Bankman-Fried as someone who knowingly committed fraud to achieve great wealth, power and influence
  Fact 2.1: The defense countered that the FTX founder acted in good faith
  Fact 2.2: The defense countered that the FTX founder never meant to commit fraud or steal
  Fact 2.3: The defense countered that the FTX founder basically got in over his head

Retrieved items:
<item 1>
SBF, riding high on FTX, reportedly offered $5B to Trump to cancel President re-run (TechCrunch, 2023-10-02T13:11:07+00:00)
Come Tuesday, our eyes will be trained on the Manhattan Federal Court for the trial of Sam Bankman-Fried, the disgraced cryptocurrency entrepreneur accused of
orchestrating “one of the biggest financial frauds in American history”: the multibillion-dollar collapse of FTX, the crypto exchange he founded and led.

SBF, as he’s known, has pleaded not-guilty to some seven charges of fraud and conspiracy. But, as we wait to hear both his version and the government’s version
of what happened, there will be another tale recounting how things played out: “Going Infinite,” a book by Michael Lewis chronicling the rise and fall of SBF,
is set to debut on the first day of the trial.

The episode has fired up a lot of people, indignant at what they feel was too-easy treatment for someone who many believe brought down the whole crypto house.

60 Minutes got rightly community noted here.
</item 1>

<item 2>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
I have been waiting for a juicy cross-examination, as I live for chaos and drama. I am beginning to think I am not going to get one.

Ellison had given, in her direct testimony, fairly damning evidence tying FTX CEO Sam Bankman-Fried to the conspiracy to take FTX customer funds. There were
fake balance sheets, one of which was sent to crypto lender Genesis. After a Genesis representative received the balance sheet, he texted Ellison to tell her
he’d spoken to Bankman-Fried — strongly suggesting that Bankman-Fried was aware of the contents of the fake balance sheet. Not great!

Sam Bankman-Fried, the founder of failed cryptocurrency exchange FTX, is on trial for seven counts of wire fraud and conspiracy. FTX was a fraud “from the
start,” the Securities and Exchange Commission alleges — with a “multi-billion-dollar deficiency caused by his own misappropriation of customer funds.” Follow
along for all the latest news and regular updates from the trial.
</item 2>

<item 3>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
The recording was later sent to Drappi, who sent it to the government. Joseph Bankman, the defendant’s father and a senior advisor to FTX’s philanthropic arm,
wasn’t in the room for the recording. Barbara Fried looked unhappy, rubbing her left temple as though she had a tremendous headache.

And in a small miracle of pacing, the government got Zac Prince, the founder and former CEO of crypto lender BlockFi, on the stand just long enough to blame
FTX’s bankruptcy for BlockFi’s subsequent bankruptcy before we broke for the day.

I’ve been asked by some people why the reporting coming out of the trial seems so skewed toward the prosecution. There’s an answer for this: the prosecution has
put together a strong, comprehensive indictment of Bankman-Fried’s behavior at FTX and Alameda. The defense, so far, has managed to do almost nothing in
response.
</item 3>

<item 4>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
If it seems like his peer group supported him, or worse, fawned over him, that’s a real problem for the industry’s reputation.”

After FTX declared bankruptcy, Bankman-Fried went on an extensive media tour, doing interviews with The New York Times’ Andrew Ross Sorkin and Good Morning
America. Even under house arrest, he did interviews, including with The New Yorker. Bankman-Fried seemed to think that if he just explained things, everyone
would understand that what he did was a mistake, not a crime.
</item 4>

<item 5>
How is it still getting worse for Sam Bankman-Fried? (The Verge, 2023-10-12T23:08:14+00:00)
The testimony set up an argument for the prosecution to bring in those tapes. The judge ruled in favor of the jury hearing the recordings and we briefly
recessed.

That was when Bankman-Fried’s mother approached the defense lawyers.

The late afternoon was short and snappy. Christian Drappi, a former Alameda software engineer who looked like a handsome funeral director in a black suit and
tie, testified briefly to set up the tape. When Changpeng Zhao, the CEO of Binance, announced on Twitter that he intended to acquire FTX, Ellison confessed the
theft of customer funds to him and a few other employees, Drappi said. The all-hands took place the following day, and was secretly recorded by an employee
who’d joined Alameda three days before.

In the recording, Ellison did indeed confess to stealing customer funds with Bankman-Fried’s approval. Drappi said he resigned less than 24 hours after the
meeting. The recording was later sent to Drappi, who sent it to the government.
</item 5>

<item 6>
The FTX trial is bigger than Sam Bankman-Fried (The Verge, 2023-09-28T12:00:00+00:00)
Bankman-Fried is accused of using “billions of dollars in misappropriated FTX customer deposits” to help buy more than $200 million of real estate for himself,
make billions of dollars of investments for his own interest, and repay Alameda’s lenders, according to the indictment, Additionally, Bankman-Fried allegedly
used more than $100 million of customer funds to make political contributions; prosecutors can show evidence of those contributions in this trial, even though
they aren’t part of the charges brought. A second trial is scheduled for March 2024, with additional charges.

Before his fall, Bankman-Fried made himself out to be the Good Boy of crypto — the trustworthy face of a sometimes-shady industry. He was also very interested
in publicity, sitting for many interviews both before and after the fall of FTX. The quick rise of FTX as an industry force was at least in part due to
Bankman-Fried’s appetite for attention.
</item 6>

<item 7>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Who is Sam Bankman-Fried, the former CEO of crypto exchange FTX? Is he a liar and a fraud? Or did he act in good faith, and like many a startup founder, fly too
close to the sun?

That answer ultimately lies with the jury, which was selected on Wednesday morning before lawyers for the government and then Bankman-Fried swapped two very
different stories of the former crypto mogul’s sudden rise and almost instantaneous fall.

Here’s what happened on the second day of the trial, which featured pointed allegations, a friend from MIT, and an audience replete with big names, including
Bankman-Fried’s professorial parents and Damian Williams, U.S. attorney for the Southern District of New York.

A conscious criminal…

The prosecution’s account of the alleged crimes by Bankman-Fried, who spent most of his day in court staring into a laptop while seated between his two
attorneys, featured a study in contrasts.
</item 7>

<item 8>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
Rather, he was willing to give up his personal wealth to make customers whole, Cohen argued.

“In the end, Sam started and built two billion-dollar businesses,” he concluded. “He didn’t steal any money.”

A Frenchman who lives in London testifies in New York

After lawyers from both sides depicted two very different Bankman-Frieds, the prosecution called its first two witnesses to the stand—and they weren’t
blockbuster names or former lieutenants-turned-government-cooperators, like Ellison.

The first was a victim: Marc-Antoine Julliard, a Paris-born cocoa trader who lives in London. In 2021, Julliard, who had coiffed hair and spoke with a strong
French accent, decided to invest in crypto and landed on FTX as his exchange of choice, where he traded cryptocurrencies like Bitcoin and Dogecoin.

On Nov. 8, in the crypto exchange’s final few days, he tried to pull out his cash and crypto.
</item 8>

<item 9>
Is Sam Bankman-Fried a bad ‘man’ or a good ‘boy’? Lawyers swap opening statements before first witnesses take the stand (Fortune, 2023-10-04T23:32:53+00:00)
“One year ago, it looked like the defendant was on the top of the world,” began Thane Rehn, a prosecutor for the government, in his opening statement. The
former CEO of FTX oversaw a supposedly thriving crypto exchange, jetted between international locales, and hobnobbed with celebrities like Tom Brady and Larry
David. He repeatedly emphasized to customers that their money was safe and secure.

But “all of that, all of it, was built on lies,” Rehn declared to the jury. “Behind the curtains, he was not what he appeared to be.” What followed was a
roughly 30-minute story that repeatedly emphasized how Bankman-Fried allegedly stole customer funds to facilitate his jet-setting lifestyle, donate millions to
political candidates, and finance risky bets.

The key to his alleged scheme? Alameda Research, a crypto hedge fund he also owned, argued Rehn.
</item 9>

<item 10>
Is Sam Bankman-Fried’s defense even trying to win? (The Verge, 2023-10-04T23:02:14+00:00)
I have never seen Sam Bankman-Fried so still as he was during the prosecution’s opening statement. The characteristic leg-jiggling was absent. He barely moved
as the prosecutor listed the evidence against him: internal company files, what customers were told, the testimony of his co-conspirators and his own words.

His hair was shorn, the result of a haircut from a fellow prisoner, the Wall Street Journal reported. He wore a suit bought at a discount at Macy’s, per the
Journal; it hung on him. He appeared to have lost some weight.

“All of that was built on lies.”

Bankman-Fried, at this time last year, had a luxury lifestyle as the CEO of crypto exchange FTX, said the assistant US attorney, Thane Rehn, in the cadence of a
high schooler delivering his lines in a student play. Bankman-Fried hung out with Tom Brady. He was on magazine covers, lived in a $30 million penthouse, and
spent time with world politicians.
</item 10>
=== END ITEM id=d784c793e8af3cf8 ===
