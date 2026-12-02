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

=== ITEM id=1cbf26af80aad030 ===
Gold sentences and facts:
Sentence 0: If your little ones are engrossed in the Pokémon world, then a fun way to engage with their hobby is with a little dress-up.
  Fact 0.0: If the reader's little ones are engrossed in the Pokémon world, a fun way to engage with their hobby is with a little dress-up
Sentence 1: That is, it’s not just kids asking Alexa a question and receiving a response.
  Fact 1.0: It is not just kids asking Alexa a question and receiving a response

Retrieved items:
<item 1>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
The study authors concluded that digital engagement – whatever the device – protects the brain. These findings reflect earlier studies that discovered that
older people who made active use of technology were less likely to get dementia.

Dr Eamon Laird, researcher in health and ageing at Limerick university, agrees that we should be encouraging older parents to try new things. And the further
out of their comfort zone they feel, the better. “It’s always good to keep the mind active and fresh,” he told me. “New challenges can help build and maintain
new brain connections and can be good for brain and overall health.”

If older people use technology to keep in touch with extended family and friends, that’s a double whammy. When my 84-year-old mother recently joined Instagram,
she not only expanded her grey matter but she also found an effective means of staying in touch with her grandchildren.
</item 1>

<item 2>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Poetry for Neanderthals Good game is good. Fun time be had by all. Me think you enjoy. That may sound like word crimes, but it’s the gist of playing Poetry for
Neanderthals. Up to six players are tasked with getting their team to guess a word or phrase using only single-syllable words. And if you don’t, be prepared to
get whacked with an inflatable club.

Price: $19.99 Amazon Walmart Target

Disney Illusion Island (Nintendo Switch) Disney Illusion Island is a terrific intro to 2D side-scrolling “Metroidvania”-style games for kids. The art style is
cute and fun, you can play with up to three others in co-op mode, and if anyone is ever struggling and gets dangerously low on health, you can give them an
in-game hug to restore their vitality.
</item 2>

<item 3>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
“What our AI is doing is taking trusted content and then figuring out what’s fun, looking at what’s fun, turning them into a trivia question — so it is doing
useful things for us at scale that we wouldn’t have been able to do without this tooling…but we feel really good about the safety guardrails that are in place
right now in terms of content,” says Venkataswamy.

To access the new experience, kids can trigger the AI-generated facts or trivia in one of two ways. They can either utter a particular phrase that kicks off
“Explore with Alexa,” like “Alexa, let’s explore animals” or “Alexa, tell me an animal fact.” But the more interesting way to use this feature is to have kids
engage in organic conversations with Alexa where this topic could come up. For instance, a kid might ask “What does a lion’s roar sound like?” or “How fast can
a cheetah run?” This would also allow kids to enter the more conversational Q&A experience.
</item 3>

<item 4>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
Me talking to myself with no phone or AirPods in sight got me some odd looks from strangers — and confused looks from some of my friends.

In terms of notifications, I like that you have some control over when you get notified. There’s a VIP Filter you can curate so that only select apps and
contacts will notify you. The glasses will play a sound whenever you get a notification, and then you can pull your phone out to check. It won’t read your
texts, but I appreciate that. I don’t love it when Siri takes 10 years to read out the URL to a funny link my friends send me, for instance. It does mean you
have to be ruthless when setting up your VIP list, however.

You can set a VIP Filter to curate your notifications, but it’s best to be ruthless here since you only hear a ping.

For testing purposes, I did try issuing a few Alexa commands while I had these at home. I was pleasantly surprised that it didn’t trip up any of my Echo
speakers.
</item 4>

<item 5>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
I do believe someday someone will build a dating app on Roblox. It’ll be very safe. It’ll be for 17-and-up people, and it’ll be an interesting way for people to
connect.

Talk to me about this advertising push you guys are also making and how it connects to the changing demographics of the user base. Are they related? And how big
do you see the ads business becoming?

I think it’s really interesting. The amount of engagement is north of 5 billion hours per month on the platform, and more and more of that is north of
17-year-old engagement. And when we think about what advertising is, a lot of it is fandom. It’s seeing a poster of something I like, maybe historically seeing
something in a newspaper. More recently seeing something as a web banner, and then more recently seeing something as a very native natural video segment or
something like that. But we do believe there’s something beyond that, which is the 3D experience.
</item 5>

<item 6>
Sarah Michelle Gellar hits out at Roblox after her son’s account gets hacked (The Independent - Life and Style, 2023-12-06T16:45:51+00:00)
According to TechCrunch, its millions of users range between ages eight and 18, although its key demographic is between nine and 15 years old.

(Instagram / Sarah Michelle Gellar)

Many social media users on X, formerly known as Twitter, were surprised by Gellar’s unexpected feud with the online gaming platform.

“This is the most important beef of 2023,” one person said, in response to Gellar’s Instagram Story post.

“Buffy vs Roblox is where all this Millennial vs Gen Z discourse has been heading,” another user joked.

While one user agreed that “being hacked on Roblox is life ruining,” someone else wondered why Gellar’s 11-year-old son was using his mother’s credit card in
the first place. “Oh please. That’s not that bad,” they said. “And I don’t know why parents let their children use their debit/credit cards on games, like, make
them pay themselves!”
</item 6>

<item 7>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
For starters, the Alexa Kids science team narrowed down the new experience, which leverages Alexa’s LLM (large language model) technology, to include only
kid-friendly fun facts and trivia questions. Initially, the content will come from just two partners, the World Wildlife Fund and A-Z animals. In time, the team
would like to expand the AI to include other areas of interest to kids, like space, music, video games and sports.

In addition, and perhaps most importantly, the generative AI experience is not happening in real time on the device.

“We want to go slow and be intentional and be measured with how we’re introducing this new tech, as well as any new tech for kids, which is why we’re not just
hooking the experience up to an LLM at runtime and kind of letting kids go at it,” explains Arjun Venkataswamy, senior product manager for Alexa Kids, in an
interview with TechCrunch.
</item 7>

<item 8>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
They choose to do things that maximize the frequency of use of that platform by children, and the duration of that use. They could end all this today if they
wanted, they could easily keep those under 13 from accessing their platform. But they’re not.”

You can read the mostly unredacted complaint here.

(This story has been updated with a comment from Meta.)
</item 8>

<item 9>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
Meta’s position that apps are somehow different, then, is a fairly extreme position to take.

“Instead of designing its products with kids’ safety and privacy in mind, Meta would rather push blame onto parents and other companies to obscure the damage
they’ve already done to young people,” said Sacha Haworth, executive director of the Tech Oversight Project, a nonprofit devoted to reigning in Big Tech, in
reaction to the news. “No one disputes that Google and Apple need to do more to protect children on their platforms, apps and devices. That fact does not
absolve Mark Zuckerberg or Meta for years of willful negligence, and this announcement shows that the company’s outright hostility toward protecting kids is
sewn into the fabric of its profit model.”

Apple and Google did not return requests for comment.

Updated, 11/15/23, 4:40 PM ET, with comment from Tech Oversight Project.
</item 9>

<item 10>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Battery-boosting software tech: Tim covers Breathe Battery Technologies, a startup that’s developed a bit of software that can be slipped into just about any
lithium-ion battery in use today — endowing it with either faster charging speeds or greater longevity.

What lies beyond ChatGPT: Anna surveyed 10 investors about the future of AI and what they believe might be the next big thing. Among other topics, they touched
on where startups still stand a chance, where oligopoly dynamics and first-mover advantages are shaping up and the value of proprietary data.
</item 10>

<item 11>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
Amazon’s Echo devices will now allow kids to have interactive conversations with an AI-powered Alexa via a new feature called “Explore with Alexa.” First
announced in September, the addition to the Amazon Kids+ content subscription allows children to have kid-friendly conversations with Alexa, powered by
generative AI, but in a protected fashion designed to ensure the experience remains safe and appropriate.

Though there are already some AI experiences that cater to younger users, like the AI chatbots from Character.ai and other companies, including Meta, Amazon is
among the first to specifically look to generative AI to develop a conversational experience for kids under the age of 13.

That also comes with constraints, however, as generative AI can be led astray or “hallucinate” answers, while kids could ask inappropriate questions. To address
these potential problems, Amazon has put guardrails into place around its use of gen AI for kids.
</item 11>

<item 12>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Within all that were families, often two or three generations, sharing in a mutual love of Pokémon.

The results speak for themselves. In recent years The Pokémon Company has recorded record profits and revenue, while the games, anime, and TCG are more popular
than ever, with both new mainline Switch entries selling over 20 million copies. The phenomenon of growing out of Pokémon is no longer a concern. Even if young
kids stop playing the video games as they grow, that doesn’t mean they won’t still engage with this world via other means. Nor does it mean they won’t introduce
their own children to the series in the future.

PokéTsume is a series that’s only possible because of a reinvention of what Pokémon can be. While, in reality, it’s a mostly light, inoffensive promotional tool
to sell games (it’s no coincidence the second episode has a scene of a young kid playing the latest entries in the series on his Nintendo Switch), it represents
everything the franchise has aimed to be in recent years.
</item 12>

<item 13>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
It relies on your phone for a connection, and that’s a pro and a con. So long as you have a stable Bluetooth connection and your phone has signal, you can use
Alexa reliably while on the go. On the flip side, you don’t have much offline usability on that front. Plus, you need to make sure the Alexa app is always open
and running in the background.

It says to just ask Alexa, but I didn’t find much to ask beyond the weather and timers.

Even so, it’s just weird to say “Alexa” in public. (You can change the wake word to Echo if that feels better, but for me, it did not.) This is an issue I have
with nearly every pair of smart glasses with some kind of voice assistant. Earbuds are a visual and cultural signal that we all implicitly understand. If I’m
talking to midair with AirPods in, you can be confident I’m on a call.
</item 13>

<item 14>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
OpenAI explores how ChatGPT can be used in the classroom

OpenAI COO Brad Lightcap revealed at a San Francisco conference that the company will likely create a team to identify ways AI and ChatGPT can be used in
education. This announcement comes at a time when ChatGPT is being criticized by educators for encouraging cheating, resulting in bans in certain school
districts.

OpenAI pauses new ChatGPT Plus subscriptions due to a “surge of usage”

Following OpenAI’s Dev Day conference, Sam Altman announced the company is putting a pause on new subscriptions for its premium ChatGPT Plus offering. The
temporary hold on sign-ups, as well as the demand for ChatGPT Plus’ new features like making custom GPTS, has led to a slew of resellers on eBay.

ChatGPT gets flagged as potentially unsafe for kids

An independent review from Common Sense Media, a nonprofit advocacy group, found that ChatGPT could potentially be harmful for younger users.
</item 14>

<item 15>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
This has to be in all ages. So we started with the notion that this is going to be a platform for six-year-olds and 60-year-olds. The most recent earnings
report, we shared that 17 through 24 is the fastest-growing segment on the platform, growing I think north of 33 percent year on year. So we’ve actually stopped
using the term “aging up” right now. We have a very substantial over-17 user base. The thing you were experiencing is we have started allowing our creators,
when you’re validated with your photo ID and we know for sure you’re 17, to start easing into some of those more mature experiences that you might consider kind
of grown-up experience.

I’ve seen some trailers, like there was one you guys showed at RDC a couple of weeks ago that looked like Grand Theft Auto in Roblox. I mean, the graphics were
very impressive.
</item 15>

<item 16>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
In this way, Meta goes through great lengths to avoid meaningfully complying with COPPA, looking for loopholes to excuse its knowledge of users under the age of
13 and maintain their presence on the Platform.

The other complaints in the lengthy lawsuit have softer edges, such as the argument that use of the platforms contributes to poor body image and that Meta has
failed to take appropriate measures. That’s arguably not as actionable. But the COPPA stuff is far more cut and dry.

“We have evidence that parents are sending notes to them about their kids being on their platform, and they’re not getting any action. I mean, what more should
you need? It shouldn’t even have to get to that point,” Bonta said.

“These social media platforms can do anything they want,” he continued. “They can be operated by a different algorithm, they can have plastic surgery filters or
not have them, they can give you alerts in the middle of the night or during school, or not.
</item 16>

<item 17>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
In June, NBC News identified 35 cases over a period of six years where adults had allegedly used the platform to kidnap, groom or sexually assault minors. The
outlet also found 165 cases where authorities were prosecuting adults for sharing CSAM over Discord or allegedly using the platform to extort young users into
sending sexual images of themselves.

In the aftermath of the report, Discord banned teen dating servers and changed its safety policies to ban the sharing of AI-generated CSAM. It also announced
new rules explicitly prohibiting any other kind of text or media content that sexualizes children. At the same time, the company introduced Family Center, a
dashboard for parents and guardians to keep track of what their teens are doing on Discord.

Discord

“Teens are still in the process of learning about themselves and what it means to be online, and our new safety features are rooted in providing them with
agency on the platform, to give them ways to learn and grow in safe and age-appropriate online spaces,” said Savannah Badalich, senior director of policy at
Discord.
</item 17>

<item 18>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Third-party Reddit app Narwhal says it hopes to survive Reddit’s app purge with a subscription plan.

Apropos “getting together,” Amanda reports that VidCon is still kickin’. For the first time, the conference hosted an industry leadership summit, where creator
economy experts and creators could hash out their grievances with the state of the business and share ideas to make the job of a creator more sustainable. That
makes sense, unlike creators raising venture capital: It’s so eye-wateringly hard to make money as a creator, I’d love to see the pitch that convinces a VC to
cut a check to a creator, with a realistic expectation of a venture-scale return.

Maybe they were hiding behind the sofa?: Sarah reports that Mastodon actually has 407K+ more monthly users than it thought — and it seems like Twitter has a lot
more traffic than Musk said. Still, the peak now is about the same as it was a decade ago, and it’s unclear what the social platform can do to encourage more
growth.
</item 18>

<item 19>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
And it’s not just generative AI, but it’s generative AI that might look and act like you in a virtual space. So that’s the more sci-fi future.

So that’s an AI trained on my Roblox persona and data to be like me?

That’s right. If you so choose and you so want that, then that could be an opportunity.

Audience Q&A

Alex Heath: Dave is very good at these Q&As. He does them a lot at his conferences.

David Baszucki: I don’t. Oh, I do them with developers.

AH: Yeah, I’m just saying give him good questions. Give him hard questions.

DB: Thank you, I think.

Cathy Hackl: Hi Alex and David. Cathy Hackl. I’m a tech and gaming executive at Journey, a Roblox player, and the mother of an 11-year-old Roblox developer that
makes about a hundred dollars a month from his builds.

DB: Oh, my gosh.
</item 19>

<item 20>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
They’re connecting, inventing, hanging out.” So I’m actually somewhat optimistic that the future of our direction is bringing people together when they can’t be
in real life.

Casey Newton: Hi. Casey Newton from Platformer. When I look at Roblox, I see something that looks a lot like an app store that increasingly looks like it wants
to be an operating system, which to me, would seem to put it on a kind of collision course with an iOS or an Android or maybe even the Oculus Store. So I wonder
how you think about that and how you think you can get to that billion daily active people without owning your own hardware.

DB: One thing to think about when we imagine millions of creators and we can go to ancient Egypt or we can go to our office or whatever in immersive 3D is that
content cannot all be shipped to the device. It’s just impossible to have that much content.
</item 20>

<item 21>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Now add in the cuteness factor of this Animal Crossing-inspired design, which comes with a digital copy of New Horizons, and there’s not much topping this
kid-friendly console.

Price: $199.99 Target

Skullcandy Jib True 2 With the 3.5mm headphone jack quickly going extinct — thanks, Apple — wireless headphones have become the main mode of listening to music.
If you’re anxious about giving your children a pricey pair of earbuds, however, Skullcandy’s Jib True 2 are here to save your budget. The inexpensive pair sound
just fine, and they have built-in Tile tracking so you can find them should your kid misplace them.

Price: $28.17+ Amazon Best Buy Walmart

Amazmic Kids Karaoke Microphone If you were a ’90s kid, you might remember those terrible echo mics.
</item 21>

<item 22>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
You all talked a little bit more about this at RDC a couple of weeks ago. Where does generative AI intersect with what Roblox does?

I think one way to think about this is three big AI clouds that are accelerating creation and supporting the platform. One of these clouds has been there for
two or three years, no one knows it. Safety, automatic translation, moderation, efficiency, we’ve been working on that for two or three years, and we probably
have 70 AI pipelines to drive the efficiency of the business and the quality of the business.

The middle cloud, which I think is a lot of energy right now — generative — how easy is it to make creation happen for everyone? Vision on Roblox would be in
addition to, say, competing on Project Runway and using digital scissors and a digital sewing machine, we would also use prompts. I’d like a blue shirt, buttons
this color, and AI will start to generate that.
</item 22>

<item 23>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
But we do believe there’s something beyond that, which is the 3D experience. For example, if we’re in a retail store together and we’re shopping and we can
remember what’s on the shelf and how it looks, whether it’s shoes or makeup or whatever, and we do think that’s going to be a very, very powerful experience for
brands.

We already have hundreds of brands on the platform. I was just seeing the most revised Gucci experience, which is radically amazing. It’s a simulation of their
runway show. And in those experiences, there’s both brand recognition, which is maybe harder to measure. There starts to be the acquisition of virtual goods:
Gucci purses and those kinds of things. And then, ultimately, there’ll be at some point, not yet really announced or promised, physical shopping as well. That
kind of shopping with your friend is a very social, fun experience.

How big do you see the ads business being?
</item 23>

<item 24>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
For $4.99, subscribers get an ad-free experience on TikTok — no other strings attached. But don’t look for the option to arrive anytime soon. TikTok says that
it’s piloting the plan in a single, English-speaking market outside the U.S. for now.

LinkedIn leans into AI tools: LinkedIn this week unveiled a string of new AI features spanning its job hunting, marketing and sales products, Ingrid writes.
They include a big update to its Recruiter talent sourcing platform, with AI assistance built into it throughout; an AI-powered LinkedIn Learning coach; and a
new AI-powered tool for marketing campaigns.

Musk comes clean about X’s metrics — maybe: In September, Elon Musk said that X users were generating a lot of content — creating 100 million to 200 million
posts every day, excluding retweets. But speaking at an event this week, X CEO Linda Yaccarino offered a contradictory figure.
</item 24>

<item 25>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Ken Russell, a Democrat who left the Miami City Commission to run for a House seat in 2022, leaned into the cringe with bait-and-switch thirst traps reminding
viewers to vote. In another video titled “Appealing to the youth vote,” he recreated Steve Buscemi’s “How do you do, fellow kids?” to encourage voter
registration.

Audience engagement doesn’t rely on forcing fun. North Carolina Rep. Jeff Jackson updates constituents on TikTok, breaking down topics like the government
shutdown in concise explanatory videos without the frills of internet humor. Even though his content is less exciting, his account has over 2.2 million
followers.

As an alternative to the politician-influencer, some campaigns are focusing on mobilizing creators who already have an engaged audience. Biden is not on TikTok,
but his digital strategy team is building an “army of influencers” to reach viewers who wouldn’t typically keep up with the White House press corps.
</item 25>

<item 26>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
So that’s why we have interest in Agility. But absolutely, if we can combine that with identification systems with manipulation systems, sortation system,
storage systems have anything and everything that we will do to innovate for our customer, right anything and everything will do to improve the safety for our
employees.

It’s a hard problem.

It’s a very, very hard problem, when you’re talking about millions and millions of different objects. Of all different sizes, and scales and weights in
dimensionality, the ability to not only grasp the item, but also identify the item, the ability to also look for damage on the item is pretty incredible. I want
to eliminate every menial, mundane, repetitive job out there. So, if I can automate that, and allow our employees to focus more on what matters, on higher level
tasking, that’s a total win. This ties into the MIT thing, too. The way it’s played out is, you replace a certain thing. So the jobs changed.
</item 26>

<item 27>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
It’s an integration of the morals of the franchise into our daily lives that epitomizes a 15-year transformation of the Pokémon brand.

The 2021 remake of Pokémon Diamond and Pearl. Image: Nintendo

To understand this, we must first cast an eye back to 2006. During the preparation for the launch of Pokémon Diamond and Pearl for the Nintendo DS, developer
Game Freak found the series at a crossroads. Sales had been on a steady decline since the original release, with the Hoenn GBA games at the time holding the
distinction as the worst-selling mainline titles in the series. The reality was that the original generation of players had graduated from playing Pokémon, and
new generations simply weren’t interested. Something had to change.

In response, the company launched the Japan-only Pokémon Garden via the country’s online Yahoo! Kids portal, an interactive experience taking you on a live tour
through the history of Pokémon, featuring mini-games and new information on the yet to be released Diamond and Pearl.
</item 27>

<item 28>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Influencer marketing agencies on both ends of the political spectrum are ramping up their recruitment faster than the Federal Elections Commission can regulate
the industry. This year, the conservative agency Influenceable has been recruiting Gen Z creators to rally behind far-right politicians and parrot GOP talking
points, without disclosing their pay. The tactic irked some Republicans, the Texas Tribune reported, including a Texas state representative who called for an
investigation into the company.

Given the resistance to Republican politicians in online spaces that attract young people, it’s unsurprising that candidates may rely on shadowy agencies like
Influenceable to do the work for them. Republican politicians have a reputation for botching even the most straightforward digital campaigns. In May, Florida
Gov. Ron DeSantis launched his presidential campaign on Twitter Spaces in an audio conversation with Elon Musk. The conversation started late and was so riddled
with technical issues that it ended after just 21 minutes. Critics on both the right and the left described the launch as a disaster.
</item 28>

<item 29>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
While it’s easy to mark 2016’s Pokémon Go as the key turning point for Pokémon in its appeal to older demographics — and it certainly was significant — the
framework for this success was paved far earlier by experiments in diversifying what Pokémon could be, whether that be through experiences like Garden or the
transformation of the anime to tell a greater array of stories within this ever-expanding universe.

For the first time, external partners were being brought in to expand the world of Pokémon beyond Ash Ketchum. OLM, long-term Pokémon animation studio since
1998, passed the baton to other studios with the production of a spinoff series: Pokémon Origins. While the studio did assist in production and animated the
finale for the four-episode series, the rest of production was a collaborative effort led by Production I.G and Xebec, and proved to be a hit with audiences
craving something new from the world of Pokémon.

Pokémon Concierge. Image: Netflix

This was just the beginning.
</item 29>

<item 30>
One year later, ChatGPT is still alive and kicking (TechCrunch, 2023-11-30T14:10:43+00:00)
“Previously you needed to have some skill, albeit not be an expert, to consistently get usable stuff out of [text-generating models]. Now that that’s changed …
[ChatGPT has] brought a very large amount of attention to and discussion about the technology.”

And ChatGPT still gets a lot of attention — at least if third-party statistics are anything to go by.

According to Similarweb, the web metrics company, OpenAI’s ChatGPT web portal saw 140.7 million unique visitors in October while the ChatGPT iOS and Android
apps have 4.9 million monthly active users in the U.S. alone. Data from analytics firm Data.ai suggests that the apps have generated nearly $30 million in
subscription revenue — a hefty amount considering that they launched just a few months ago.

One of the reasons for ChatGPT’s enduring popularity is its ability to conduct conversations that are “convincingly real,” according to Ruoxi Shang, a
third-year PhD student at the University of Washington studying human-AI interaction.
</item 30>

<item 31>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
"People feel good and are enhanced by interactions with others, and those feelings cannot be replicated by connecting through a phone."

"Kids' brains aren’t fully developed, so they aren’t able to sniff out who is safe on the other end of the chat or the game."

Kelman warned parents that smartphone usage triggers the same dopamine release as drugs, as apps are designed to "reel kids in and keep them hooked."

"[Parents] are the ‘drug dealer’ in this analogy, so please think twice before free rein is given," she said.

"Withdrawal is common as well, so be prepared for a lot of pushback when you try to limit the use of their phones and other tech devices," Kelman warned.

The therapist's biggest rule for cracking down on daily phone usage among kids is to delay phone access for as long as possible.

"Parents are giving their kids phones at young ages and kids are hooked quickly," she said.

"Forget what friends are doing — and delay this as long as you can," she advised.
</item 31>

<item 32>
With Amo, the founder of Zenly wants to make social apps social again (TechCrunch, 2023-11-19T12:07:20+00:00)
I’ve been using the app for a little bit more than a week, and I can already see some trends spreading around the small community of beta users. You can see who
originally created a sticker as it moves around from one wall to another. Some users have put nice shelves so they can neatly categorize everything that matters
to them. A user created a guestbook section on her profile. “If you’re dropping by, please leave a note here,” she wrote.

A few video games rely heavily on the player’s creativity to have fun, such as Minecraft or recent Zelda games. In these games, you can create your own fortress
or build your own vehicle.

And that’s also the main concept behind ID. Amo gives you the creative tools and a limitless Figma-like canvas. Now, it’s up to the community to figure out what
they want to do with it. And the best part is that it doesn’t look like any other social app out there.
</item 32>

<item 33>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
🎄 thanks for your patience while we found more gpus. — Sam Altman (@sama) December 13, 2023

OpenAI and Axel Springer partner up for a “real-time” ChatGPT news deal

OpenAI has struck a new deal with Berlin-based news publisher Axel Springer, which owns Business Insider and Politico, to “help provide people with new ways to
access quality, real-time news content through our AI tools.” OpenAI will train its generative AI models on the publisher’s content and add recent Axel
Springer-published articles to ChatGPT.

Stanford researchers say ChatGPT didn’t cause an influx in cheating in high schools

New research from Stanford University shows that the popularization of chatbots like ChatGPT have not caused an increase in cheating across U.S. high schools.
In a survey of more than 40 U.S. high schools, researchers found that cheating rates are similar across the board this year.
</item 33>

<item 34>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Rather than a series for children, Pokémon now promises something for everyone. And those new adults seeking direction in life might find a fellow directionless
20-something employee more relatable than a kid wanting to be a Pokémon Champion. Frankly, it’s a way to see they aren’t alone, no different from how your party
of pokémon kept you company through the deepest caverns of Mt. Moon.
</item 34>

<item 35>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
Jay Peters: Hi. Jay Peters with The Verge. You mentioned walled gardens in terms of PlayStation and Xbox, but I kind of feel like Roblox is its own walled
garden. We see lots of other shared virtual experience apps like Fortnite or Meta’s Horizon Worlds. Is there any chance or any thinking on some kind of
interoperability between all that stuff?

DB: I think there are two types of interoperability. One would just be on valuable items like a pair of shoes from Nike and whether the NFT supports the
interchange. That may not be a 3D graphical technical spec; that may be a little bit more of a cloud ownership spec. I think that this genre is evolving so
quickly to network hundreds of people to have realistic 3D. Are my shoes ultimately made of leather? Do they actually bend and flex? The technology is going to
go so quickly here that any 3D interchange is going to be almost like a five-year-old file format.
</item 35>

<item 36>
Robotics Q&A with Boston Dynamics’ Aaron Saunders (TechCrunch, 2023-12-09T16:05:51+00:00)
For the next few weeks, TechCrunch’s robotics newsletter Actuator will be running Q&As with some of the top minds in robotics. Subscribe here for future
updates.

Part 1: CMU’s Matthew Johnson-Roberson

Part 2: Toyota Research Institute’s Max Bajracharya and Russ Tedrake

Part 3: Meta’s Dhruv Batra

This time it’s Boston Dynamics CTO, Aaron Saunders. He has been with the company for more than 20 years, most recently serving as its vice president of
Engineering.

What role(s) will generative AI play in the future of robotics?

The current rate of change makes it hard to predict very far into the future. Foundation models represent a major shift in how the best machine learning models
are created, and we are already seeing some impressive near-term accelerations in natural language interfaces. They offer opportunities to create conversational
interfaces to our robots, improve the quality of existing computer vision functions and potentially enable new customer-facing capabilities such as visual
question answering.
</item 36>

<item 37>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
His argument essentially was that the improvements and safety features Meta was implementing were not enough and not effective.

However, a policy position like the one Meta announced today is not something that would have been rushed out in a matter of days as a PR response to Bejar’s
claims, but something Meta has been stewing on for some time. After all, the app stores already have age guidelines, so it would seem to follow that they should
also enforce them, if enforcement is to be regulated — or that seems to be Meta’s thinking.

If anything, the call to bring the app stores into the fight is a response to the lack of action in Congress to pass online child safety regulations, like the
hotly debated KOSA (the Kids Online Safety Act) leaving U.S. states to individually create laws due to a void of federal guidelines.

Utah, for instance, passed a measure that will require social networks to give Utah parents access to their children’s posts, messages and comments, and would
block social media access during certain hours.
</item 37>

<item 38>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
The Code Conference wrapped up a few days back, and we’re bringing you the last of our interviews from the event. My friend and colleague, Verge deputy editor
Alex Heath, sat down to chat with Roblox CEO David Baszucki live onstage.

Earlier this year, Roblox announced grand plans to build an audience of adults. You probably think of Roblox as a kid thing — we reported in 2020 that half of
all US kids under 16 had played it — but the last time David and Alex chatted, the company had big plans to change all that, and Alex asked how all of that was
going.

Listen to Decoder, a show hosted by The Verge’s Nilay Patel about big ideas — and other problems. Subscribe here!

Roblox is determined to be a platform, even more than a product — something users can develop games and experiences within. It sounds quite a lot like a
metaverse idea, but you’ll hear David say he doesn’t particularly like using that term.
</item 38>

<item 39>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
A social social network network: Lauren reports that a former TikTok employee is building a social app for content creators to network and “spill the tea,” so
creators can help each other out making better, more engaging content.

X may go ad-free?: It appears that X (formerly Twitter) is testing three tiers of its Premium service, its CEO says. Under the hood, code shows one tier may be
ad-free. If it’s also troll free, please take my money right now.

Top reads on TechCrunch this week

A lot of amazing news on the site this week, but if we go by the raw numbers, here are the most popular stories — the ones that I didn’t already cover above,
that is.

Passwords? We don’t need no steenkin’ passwords: Passkeys are a phishing-resistant alternative to passwords that allow users to sign in to accounts using the
same biometrics or PINs they use to unlock their devices or with a physical security key. Google is now making it the default sign-in method for all users.
</item 39>

<item 40>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
In the case of Hurry Up Chicken Butt, kids get to play a silly game of hot potato with their parents while getting a bit of exercise and physical activity in
the process. The fast-paced game is easy to learn, yet it gets both kids and parents playing and laughing together.

Price: $19.99 Target Exploding Kittens

Furby Furby is back, baby! The new version of the voice-activated animatronic plushie features all kinds of responses, dances, and songs built into it. Most
importantly, though, the resurrected ’90s toy is a completely offline experience with no “smart” functionality to speak of, meaning your kid won’t be pinging a
cloud server every time they speak.

Price: $49 Amazon Walmart

Original Bazooka Bubble Gun Holy crap, kids love bubbles! Like, wow, the sheer joy on a child’s face every time they see those soapy floating spheres is
unmatched. So why not go full-tilt with a bubble bazooka?
</item 40>

<item 41>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
And I think our vision of what we’re working on goes really almost to the future of communication. It goes to the evolution of the mail system, to the telegraph
system, to the phone system, to, as we saw in covid, the video system. We just think inevitably there’s a generation beyond that, which is immersive 3D
communication, whether it’s playing together, whether it’s trying to graduate from high school together during the midst of covid, whether it’s a simulation of
our Roblox office inside Roblox. We go and have a simulation of our office, and we come together for serendipitous events, whether it’s going to a concert. So
our belief is, this type of technology is bigger than gaming. Gaming is a part of it, side-by-side concerts and working together, so I think we’ve evolved to a
utility vision of this type of platform.

I think you made a prediction at RDC a couple of weeks ago about dating.
</item 41>

<item 42>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
I’d like a blue shirt, buttons this color, and AI will start to generate that.

So AI generative is very interesting for avatars, for clothing, for 3D experiences to really bring creation to everyone, and we’re deep in on that. We’ve
already shipped AI code generation to help creators create. We’ve shipped AI material generation. I think having a company with amazing... A lot of user data
flowing can help support and train those types of models.

“There’s a third cloud way out there, which is starting to imagine having a virtual doppelganger ... that’s the more sci-fi future.”

There’s a third cloud way out there, which is starting to imagine having a virtual doppelganger, for example. If you wanted someone to take your place, if you
wanted someone to meet me for five minutes before our meeting to just kind of figure things out, I think that’s the way-off-far future.
</item 42>

<item 43>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
In its privacy policy, the ChatGPT maker makes a passing acknowledgement of the objection requirements attached to relying on “legitimate interest” (LI),
pointing users towards more information about requesting an opt out — when it writes: “See here for instructions on how you can opt out of our use of your
information to train our models.”

What controversies have surrounded ChatGPT?

Recently, Discord announced that it had integrated OpenAI’s technology into its bot named Clyde where two users tricked Clyde into providing them with
instructions for making the illegal drug methamphetamine (meth) and the incendiary mixture napalm.

An Australian mayor has publicly announced he may sue OpenAI for defamation due to ChatGPT’s false claims that he had served time in prison for bribery. This
would be the first defamation lawsuit against the text-generating service.

CNET found itself in the midst of controversy after Futurism reported the publication was publishing articles under a mysterious byline completely generated by
AI.
</item 43>

<item 44>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
So the jobs changed. The jobs exist, but it’s a big sweeping change.

If I visit the labs, I’ll see these sorts of experiments in action.

Yeah. If you were to go to outside of Nashville today, you would see Proteus working with our Cardinal arm. You’d get to see the interoperability. We have the
Proteus drives moving carts to the outbound docks. If you were to go down to Hou 6 just outside of Houston, you would see Sequoia fulfilling orders today, right
in time for holiday shopping.

What role do people play in that picture?

People will always be at the center of a robotics universe. We know more robots, more jobs that we see through the productivity increases that we have.

[The MIT study] sounds like it’s largely about perception and what people think of robots, rather than job numbers specifically.

I’m not sure. It’s wherever [MIT professor Julie Shah] wants to take it.
</item 44>

<item 45>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
These efforts led to the establishment of the Pokémon With You Foundation, aiming to provide support for disadvantaged communities even beyond this initial
tragedy, expanding to everything from providing free educational materials and food drives for struggling children to funding scholarships. This was soon
followed by partnerships with local governments across Japan for tourism initiatives, seen everywhere from Yokohama’s yearly Pikachu Outbreak to the Pokémon
Local Acts initiative, which loans pokémon out to flog local delicacies and hotspots, while serving as the origin of the country’s charming Pokémon-themed
manhole covers.

Pikachu appears on a manhole cover in Yokohama. Photo by Stanislav Kogiku / SOPA Images / LightRocket via Getty Images

This diversification naturally included merchandising. Many of the 10-year-olds who played the initial games were now adults with families of their own.
</item 45>

<item 46>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $10+ Amazon We’re Not Really Strangers Toys R Us

Kit Adam mechanical keyboard Building a mechanical keyboard is a hobby oft-enjoyed by nerdy adults, but what if you could build one with Legos? The Kit Adam by
KBDcraft is just that: a hot-swappable 60 percent board with a case constructed of Lego-style bricks. Not only does that make it simple and fun to build
together but it also makes it infinitely customizable with your pieces.

Price: $99.99 KBDcraft

BuddyPhones Cosmos Plus Headphones built for kids are low key some of the best gadgets parents can own. They come in handy while doing homework and can go a
long way in keeping things a little less hectic during screen time, especially in the car. The noise-canceling BuddyPhones Cosmos Plus feature both wireless and
wired connectivity, an included case, shareable audio, and — most importantly — a volume limiter to protect young ears.

Price: $79.90+ Amazon Walmart BuddyPhones

The Super Mario Bros.
</item 46>

<item 47>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
One stated goal, according to the lawsuit, was specifically to “grow [Monthly Active People], [Daily Active People] and time spent among U13 kids.”

It’s important to note here that while Meta does not permit accounts to be run by people under 13, there are plenty of ways it can lawfully and safely engage
with that demographic. Some kids just want to watch videos from SpongeBob Official, and that’s fine. However, Meta must verify parental consent and the ways it
can collect and use their data is limited.

But the redactions suggest these under-13 users are not of the lawfully and safely engaged type. Reports of underage accounts are reported to be automatically
ignored, and Meta “continues collecting the child’s personal information if there are no photos associated with the account.” Of 402,000 reports of accounts
owned by users under 13 in 2021, fewer than 164,000 were disabled.
</item 47>

<item 48>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
“U.S. states are passing a patchwork of different laws, many of which require teens (of varying ages) to get their parent’s approval to use certain apps, and
for everyone to verify their age to access them,” she wrote. “Teens move interchangeably between many websites and apps, and social media laws that hold
different platforms to different standards in different states will mean teens are inconsistently protected,” Davis said.

Meta’s proposed “better way” of requiring parents to manage a teen’s app downloads pushes the burden back to the app stores and to parents, who often today do
not monitor or manage their teens’ smartphone use. But while it’s true that the app stores and smartphone makers would know the ages of their users, requiring
parents to approve apps is the equivalent of overriding parental discretion and choice.

Other entertainment ratings — like those for TV, movies or video games — are meant to be guidelines for parents, not laws. Meta’s position that apps are somehow
different, then, is a fairly extreme position to take.
</item 48>

<item 49>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
As the show develops, the lessons from the game form the basis of a pseudo-episodic tale about Madoka’s life at the company. The struggle to connect with a new
client is paralleled by the way pokémon won’t listen to you until you’ve proven your worth with gym badges. Learning and improving on the job is the experience
that turns a flailing, floundering Magikarp into a job-leading Gyarados. And so on.

The show can come across a bit silly in places, and it struggles with communicating itself by making its Pokémon overlay at times difficult to take seriously.
But there’s heart: there are plenty of touches that represent a series made with love, such as how characters have their own sprites integrated into the
gameplay of Pokémon Red.

With PokéTsume, Pokémon isn’t just a virtual journey to become a champion. It’s a lesson we take with us into our daily lives long after our adventure is at an
end.
</item 49>

<item 50>
Republicans still don’t know how to talk to young voters online (TechCrunch, 2023-10-02T21:42:14+00:00)
Neither is recycling press releases as posts. To keep up with the evolving culture, candidates are expected to be content creators as much as they are
politicians, regardless of the social media platform they’re using. Authenticity is currency online, even if it’s manufactured by a team of strategists.
Candidates don’t need to have the innate knack for posting for successful campaigns, Riedl said, as long as they hire someone who does.

Gen Z voters are particularly resistant to flagrant pandering, and quick to shut down any forced pop culture reference as cringe. Cringe exists across party
lines — Hillary Clinton’s “Pokémon Go to the polls” still haunts the internet — but candidates don’t need to rely on youth culture to build followings.

Memeing throughout his campaign worked for Fetterman, Henry said, because that dry humor aligns with his background as “a guy from rugged Pennsylvania” who
“doesn’t try to act cool.”
</item 50>

<item 51>
Walks, tech and protein: how to parent your own parents (The Guardian, 2023-10-10T09:00:35+00:00)
In the last few years I’ve witnessed friends and family dashing to help parents with poorly designed online banking systems, unruly fridge alarms, “upgraded”
software that has changed beyond recognition, apps and phones that don’t function as expected, and numerous other technical challenges.

Frankly, technology is often baffling to me, too. Luckily I have kids who delight in parenting me – advising, explaining and guiding me on all things digital.
But studies suggest that this helpfulness might not be as beneficial as we think. Grappling with new and baffling things forces the ageing brain to work in
novel ways. A recent study from the University of Texas involving more than 200 elderly adults found that those who engaged with technology had better cognition
and memory than their non-engaging peers.

Digital engagement – whatever the device – protects the brain

Even the stress we experience while battling with our computer can be helpful, sharpening our mental acuity. The study authors concluded that digital engagement
– whatever the device – protects the brain.
</item 51>

<item 52>
Robotics Q&A with Boston Dynamics’ Aaron Saunders (TechCrunch, 2023-12-09T16:05:51+00:00)
When would you pay as much for a robot as you would a car? When it achieves the same level of dependability and value you have come to take for granted in the
amazing machines we use to transport us around the world.

What important robotics story/trend isn’t getting enough coverage?

There is a lot of enthusiasm around AI and its potential to change all industries, including robotics. Although it has a clear role and may unlock domains that
have been relatively static for decades, there is a lot more to a good robotic product than 1’s and 0’s. For AI to achieve the physical embodiment we need to
interact with the world around us, we need to track progress in key technologies like computers, perception sensors, power sources and all the other bits that
make up a full robotic system. The recent pivot in automotive towards electrification and Advanced Driver Assistance Systems (ADAS) is quickly transforming a
massive supply chain. Progress in graphics cards, computers and increasingly sophisticated AI-enabled consumer electronics continues to drive value into
adjacent supply chains.
</item 52>

<item 53>
Microsoft Activision: What does deal mean for gamers? (BBC News - Technology, 2023-10-13T23:01:24+00:00)
Meanwhile Sophie, who was named Ubisoft's content creator of the year, told the BBC she "just wants the games to win".

"We want everyone to be able to play video games that they want to play, we want them to be accessible for everyone," she said.

"Obviously, we're going to have our opinions, but if the end result is good games, that's fine with us."

This Instagram post cannot be displayed in your browser. Please enable Javascript or try a different browser. View original content on Instagram The BBC is not
responsible for the content of external sites. Skip instagram post by cadaea Allow Instagram content? This article contains content provided by Instagram. We
ask for your permission before anything is loaded, as they may be using cookies and other technologies. You may want to read Meta’s Instagram cookie policy,
external and privacy policy, external before accepting. To view this content choose ‘accept and continue’. Accept and continue The BBC is not responsible for
the content of external sites.
</item 53>

<item 54>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Over 5 million unique users accessed Yahoo! Kids every month at this time, all within the series’ core target demographic. In the end, the project proved
successful, with Diamond and Pearl selling one-third more copies than its predecessors Ruby and Sapphire before eventually eclipsing the lifetime sales of those
titles.

Notably, at the time, it was one of the company’s biggest attempts at diversifying the brand since its initial launch. Following the initial multimedia blitz,
and the introduction of a World Championships and competitive circuit for the video games and TCG, the series remained relatively static. At this point, Pokémon
was yet to truly experiment with online distribution and promotion, nor had attempts been made to branch out beyond the series’ core audience and multimedia
properties following the initial surge in popularity.

As such, Pokémon Garden was the first real attempt at expanding the core experience of Pokémon to other platforms and audiences.
</item 54>

<item 55>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
It is aiming to help any software play nice with ChatGPT and other LLM ecosystems.

What big eyes you have: Adobe continues to push for easier image editing, showing off its Project Stardust as a sneak preview of its next-gen AI photo editing
engine.

Holding back the tide: Creatives across industries are strategizing in a campaign that targets potential corporate abuse of AI technology. The conglomeration is
realistic about the ways that musicians and some other creatives could benefit on an individual level from automating parts of their work. The goal is that AI
tools “become ways for individual humans to make more money, work less, and compete with the corporations that exploit them.”

Tech you can touch

A while back I argued that Apple’s new AR headset is a game-changer for startups. It seems that’s likely the case at the high end. But more in the realm of
affordability, Meta Quest 3 takes a step closer to mainstream AR/VR, Brian reports.
</item 55>

<item 56>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
), that it truly needs to feel absolutely confident before it begins implementing new technologies into its workflows.

Another noteworthy piece of news is an Amazon, MIT/Ipsos partnership designed to gauge what both workers and consumers think about industrial robots.

“The key to effective teamwork is building a shared understanding of what our partners will do and what they will need to be successful,” says MIT’s Julie Shah.
“Our research shows that the best way to optimize human-robot team performance is to develop robots that are active collaborators in helping a human to learn
about their capabilities, limitations and behaviors.”

I do think human perception of robots is a question worth asking, but I would love to see a study with such financial and academic resources digging more deeply
into questions around short- and long-term displacements.

During his presentation, Brady addressed the jobs question accordingly:

We have more than 750,000 mobile robots in our operations and thousands of other robotic systems that help move, sort, identify and package customer orders.
It’s taken us more than 10 years to reach this scale.
</item 56>

<item 57>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
A person can also specify their family size, so the text-generating AI can give responses about meals, grocery and vacation planning accordingly.

The FTC is reportedly investigating OpenAI

The FTC is reportedly in at least the exploratory phase of investigation over whether OpenAI’s flagship ChatGPT conversational AI made “false, misleading,
disparaging or harmful” statements about people.

TechCrunch Reporter Devin Coldewey reports:

This kind of investigation doesn’t just appear out of thin air — the FTC doesn’t look around and say “That looks suspicious.” Generally a lawsuit or formal
complaint is brought to their attention and the practices described by it imply that regulations are being ignored. For example, a person may sue a supplement
company because the pills made them sick, and the FTC will launch an investigation on the back of that because there’s evidence the company lied about the side
effects.

OpenAI announced the general availability of GPT-4

Starting July 6, all existing OpenAI developers “with a history of successful payments” can access GPT-4.
</item 57>

<item 58>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
Clay Christensen has this concept of jobs to be done. Who are they firing? What jobs are they firing in order to be on Roblox?

I asked this from the point of view of a parent of three kids, the middle of whom — for all intents and purposes, it’s crack when it comes to Roblox. It’s
highly, highly regulated by her parents.

AH: Yeah, how dystopian is this going to be?

DB: Yeah. We’re actually very optimistic. And I think we’re optimistic because, in the specter of social media, there’s a wide range of things that people do on
social media. Some consume a lot of short video content and trigger dopamine. Some are “compare my life with your life and accelerate FOMO.” Some are hopefully
similar to the feeling of, “Well, my kid’s on the phone with their friends. They’re connecting, inventing, hanging out.”
</item 58>

<item 59>
Alexis Ohanian says he’s a ‘techno optimist,’ despite social media’s impact on society (TechCrunch, 2023-10-31T17:21:47+00:00)
It won’t always be right, though. But it becomes the epicenter of where the conversation is. And then I’ll think what percentage of our population really wants
to earnestly take the breath and say, let me stop doomscrolling, and let me just wait until people can do the work, synthesize it and then help me react?” he
continued.

“We are also so plugged into all these storylines, whether it’s from traditional media, whether it’s from user-generated — someone on their phone, you know,
posting to a Telegram group. We are overwhelmed and overloaded, and it’s unfortunately appealing to the worst parts of a lot of our instincts,” Ohanian added.

In part, some of the issues around how social media platforms developed had to do with how the companies were originally developed. Ohanian, for example, shared
that Reddit grew out of his running of a forum site in college, when he believed that online community felt as real as offline.
</item 59>

<item 60>
Meta turned a blind eye to kids on its platforms for years, unredacted lawsuit alleges (TechCrunch, 2023-11-27T21:20:32+00:00)
It’s difficult to extrapolate from the 2015 and 2020 numbers to today’s (which, as we have seen from the evidence presented here, will almost certainly not be
the whole story), but Bonta noted that the large figures are presented for impact, not as legal justification.

“The basic premise remains that their social media platforms are used by millions of children under 13. Whether it’s 30 percent, or 20 or 10 percent… any child,
it’s illegal,” he said. “If they were doing it at any time, it violated the law at that time. And we are not confident that they have changed their ways.”

An internal presentation called “2017 Teens Strategic Focus” appears to specifically target kids under 13, noting that children use tablets as early as 3 or 4,
and “Social identity is an Unmet need Ages 5-11.”
</item 60>

<item 61>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
It’s taken us more than 10 years to reach this scale. During that time, Amazon has hired hundreds of thousands of employees to work in our operations. We take a
purpose-driven approach to how we design and deploy technology at our facilities and we consistently prioritize using robots to support safety and ease everyday
tasks for our employees.

One other bit before we move on to the interview. At the top of the second day, an Amazon rep noted, “Every one of our teams is working on building generative
AI applications.” That jumped out at me, for obvious reasons, but as the event pressed on into specifics around drone and robotics plans, the topic largely fell
away.

I kicked off my conversation with Tye Brady with a few questions on the subject.

The subject of generative AI came up earlier in the day, but it was largely absent from the robotics conversations. How is your team thinking about the subject?

I’ll talk about machine learning and then generative AI.
</item 61>

<item 62>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $39.88+ Walmart Target GameStop

Magna-Tiles Jungle Animals (25-piece set) It’s a proven fact that everything is more fun with magnets. Don’t believe us? Just ask any four-year-old child.
Magna-Tiles’ jungle-themed set unites two things most kids love: animals and magnets. How do they work? Who knows? Nor do we think anyone is going to care when
there’s a caiman and magnetic sloth this adorable involved.

Price: $39.99 Amazon Walmart Macy’s

Pokémon Matching Family Pajamas The family that Thunder Shocks together stays together. If your little ones are engrossed in the Pokémon world, then a fun way
to engage with their hobby is with a little dress-up. Who needs cheesy red flannel and holiday PJs when you can wear the many expressions of Pikachu? It’ll make
for much cuter family photos, I assure you.
</item 62>

<item 63>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
There’s also communication where grandma and grandpa are sitting at the kitchen table, and I think AR starts to support that vision of some people are on VR
devices, some people are on AR devices. You can either put grandma and grandpa in the chair, or you can go to the favorite family destination. So I think it’s
very interesting.

We’re going to have time for Q&A in a few minutes, so get your questions ready. We’ll have time for three or four questions.

You and I, a few months ago when we did the interview for Decoder, we talked a lot about AI and this kind of analogy to... I don’t know if people have seen the
last season of Westworld. The main character has this job where she just goes in and talks to a computer and creates virtual worlds as a narrator. And you said
you see that happening on Roblox in the not-too-distant future. You all talked a little bit more about this at RDC a couple of weeks ago.
</item 63>

<item 64>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
A version of this post first appeared in TechCrunch’s weekly robotics newsletter, Actuator. Subscribe here.

Last week was a busy one for robotics. We had RoboBusiness in the Bay, ROSCon in New Orleans and Amazon’s Delivering the Future event in Seattle. I ended up
choosing the latter, as I’d gotten quite a bit out of the 2022 version of the event, held at a fulfillment center outside of Boston.

This year’s event was two days. The first was held inside the Spheres, the big, glass pair of geodesic domes outside the company’s South Lake Union
headquarters. The spaces are actually multifloor functional greenhouses, so it’s a bit of a temperature adjustment coming in from Seattle October weather. That
said, it’s pretty great being inside a muggy glass structure in the rain — an opportunity one gets only 150 or so days a year.

Amazon made a number of announcements on the robotics front this year.
</item 64>

<item 65>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
For users, we don’t want them to be gated from having these custom experiences at their fingertips,” Cherry Park, director of product marketing at Discord, told
Engadget. “In terms of the way we architecture and build it, there are a couple of solutions. Some are easier, some are more difficult, and you're going to see
us experiment with a few of them over the next few quarters.”

Discord promised to share more about its efforts around app portability in the near future. In the meantime, Nitro subscribers will get a chance to test new
features before they become available to the public.

Update, October 20, 2023, 11:20 AM ET: This story has been updated to note that these feature are rolling out in the coming weeks, not this week as the post
originally said. We also removed a mention that Discord would automatically delete potentially sensitive content from strangers. This was originally part of a
briefing we received on the new features, but it was not included in the final release.
</item 65>

<item 66>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $116.10+ The Shop at The Broad MoMA Design Store

Arteza Gel Ink Pens (60-pack) Some kids will always complain about school and homework, but the right set of pens can make both just a teeny-tiny bit more
enjoyable. These long-lasting gel pens from Arteza are great for writing, drawing, coloring, or just doodling. The metal-tipped pens come in a wide range of
colors, too, with metallic, pastel, and glitter finishes.

Price: $17.84+ Amazon Target Arteza

We’re Not Really Strangers Kids Edition Having deeper conversations with children is rarely easy, but the kids edition of We’re Not Really Strangers is an
enjoyable exercise that gets both adults and children closer to the same wavelength. The thoughtful prompts are likely to elicit unexpected answers from both
you and your kids, and the rainbow-colored pencils are a playful touch.
</item 66>

<item 67>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
We’ve always used the term “human co-experience” or “bringing people together.” The metaverse context, as we know, was coined with the book Snow Crash a long
time ago. And it’s interesting. It’s gone and ebbed through various flows. But I guess we imagine this more as a communication and connection platform. We’ve
never really used the term metaverse a lot, and I think going forward, we’ll probably always think of ourselves as a communication and connection platform.

Alex Kruglov: Hi, my name is Alex Kruglov. I run a startup called pop.in, which is also in the social gaming space but for a much older user base. I’m curious:
when you think about 24 hours in a day and you talk about the future that you see with a billion daily actives and all kinds of time spent not just playing
games but anything from dating to shopping and so on, what are people not going to be doing and switching?
</item 67>

<item 68>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $8.95+ Amazon Mark-My-Time

Echo Dot Kids (fifth-gen) The animal-themed kids version of Amazon’s latest Echo Dot boasts all the same features as the regular model but comes equipped with a
selection of age-appropriate games. The Alexa speaker also comes with a one-year subscription to Amazon Kids Plus (which houses a large assortment of
audiobooks) and a two-year accident protection plan.

Price: $27.99 Amazon Best Buy Target

Shadows in the Forest Shadows in the Forest is a cute tabletop game you can play in the dark, a la flashlight tag. Anywhere from two to seven players can join
in on this asymmetrical game, which is easy enough to play for the whole family. One player uses the lantern to search for the other players’ Shadowling
characters, encouraging the group to work together.

Price: $31.99 Amazon Legacy Toys

A Very Spidey Christmas Remember that brief gag from Spider-Man: Into the Spider-Verse about Spider-Man having a Christmas album? No?
</item 68>

<item 69>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Illustration by Sarah Oh / The Verge Read next: Pokémon Sleep helped me catch ’em all — all the z’s, that is

Much of the opening episode of the series plays out as a nostalgic parallel between the trials of working life and the journey to become a Pokémon Master. The
childhood friend who works for another company is your rival. The product presentation to an investment CEO with the company’s status on the line is a gym
battle.

She rediscovers Pokémon in a box of items sent from her mother and begins to replay this formative adventure; there are clips of the game or shots where we see
the joy on the faces of both child and adult Madoka from the dim glow of the Game Boy screen. Pokémon love even intertwines with the music scoring the series: a
relaxing bar plays a slow jazz-infused rendition of the Pokémon Center theme, just like how a synth rendition of Pallet Town marks the start of Madoka’s
journey.
</item 69>

<item 70>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
No? Well, it doesn’t matter. The important part is you can actually buy a five-song EP on vinyl of Spidey’s real-life holiday album, one that features songs
from Shameik Moore, Chris Pine, and Jake Johnson. Yes, there’s even that Xmas classic, “Spidey-Bells.”

Price: $19.99+ Merchbar Discogs Marketplace

Pokémon Carry Case Playset Backpacks for children are universally cute, sure, but each and every one of them would be infinitely cooler if they opened into a
pokémon playset. This plastic backpack does just that, unfolding to reveal a collapsible climbing wall, a sparring platform, and other arid environments for
small two-inch plastic pokémon to play or battle in.

Price: $33.99+ Walmart Target Macy’s

Hurry Up Chicken Butt The best children’s games are the ones that get them learning or doing something positive without even realizing it.
</item 70>

<item 71>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Image: TV Tokyo

But what even is PokéTsume? Prior to the premiere of the series in Japan last month, there had only been one prior attempt at live-action storytelling within
the world of Pokémon: 2019’s Detective Pikachu. Unlike Ryan Reynolds’ wisecracking gumshoe Pikachu, PokéTsume was the first Japanese live-action foray into
Pokémon and doesn’t even take place within the universe of the games.

In this series, we follow Madoka Akagi, portrayed by popular Japanese idol Nanase Nishino of Nogizaka46, a recent graduate moving out of her childhood home to
live in the city and follow her dream of becoming a creator with an upstart company called ADventure. She played Pokémon Red and Blue (Red and Green in Japan)
when she was a kid but has long since grown distant from the franchise.
</item 71>

<item 72>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
How big do you see the ads business being? Is it something that could potentially be as big as your core business today?

“Our CFO’s friend was ... walking by a Vans store, and younger people wanted to go in there because they were familiar with that from Vans World on Roblox.”

It’s interestingly big. We’re in a great position because we generate a really good business without advertising. So it gives us an opportunity to layer this in
for older people in a very civil way, in a very careful way. But I think it’s arguably undetermined how big it is. We will see based on the power of the
memories that people have in their brands. Anecdotally, our CFO’s friend was in Santa Monica and walking by a Vans store, and younger people wanted to go in
there because they were familiar with that from Vans World on Roblox. So building digital memories and connecting with brands that are fun and exciting and then
merging that with the physical world is new, uncharted territory.
</item 72>

<item 73>
ChatGPT: Everything you need to know about the AI-powered chatbot (TechCrunch, 2023-09-28T20:03:39+00:00)
The private equity company that owns CNET, Red Ventures, was accused of using ChatGPT for SEO farming, even if the information was incorrect.

Several major school systems and colleges, including New York City Public Schools, have banned ChatGPT from their networks and devices. They claim that the AI
impedes the learning process by promoting plagiarism and misinformation, a claim that not every educator agrees with.

There have also been cases of ChatGPT accusing individuals of false crimes.

Where can I find examples of ChatGPT prompts?

Several marketplaces host and provide ChatGPT prompts, either for free or for a nominal fee. One is PromptBase. Another is ChatX. More launch every day.

Can ChatGPT be detected?

Poorly. Several tools claim to detect ChatGPT-generated text, but in our tests, they’re inconsistent at best.

Are ChatGPT chats public?

No. But OpenAI recently disclosed a bug, since fixed, that exposed the titles of some users’ conversations to other people on the service.
</item 73>

<item 74>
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
</item 74>

<item 75>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
This led to the launch of monpoke, a special line of Pokémon-themed items for infants, as well as the now-discontinued Pokémon Shirts, which sold button-up
shirts and formal workwear based on various pokémon.

With each of these efforts, alongside the launch of Pokémon Go — which gave lapsed older audiences an accessible reentry point that could fit around their busy
schedules — the franchise was suddenly less of a gaming curio and more an ingrained facet of modern life.

By the time the 2023 Pokémon World Championships rolled around, the first to be held in Japan in Yokohama, the aforementioned Pikachu Outbreaks were transformed
into a city-wide takeover. Beyond the competition and Pikachu marches were drone shows, pop-up Pokémon Centers, an orchestral concert, an entire cruise ship
transformed into the SS Anne, food collaborations, photo spots, station takeovers, and more. Yokohama felt less like a typical Japanese city and more like a
location ripped directly from the world of Pokémon itself.
</item 75>

<item 76>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
The article is well worth a read, to figure out in which circumstances you can expect a decent return on investment on your event-going antics.

Today’s newsletter is going to be a bit more to the point than usual: I’m laid up at home with pneumonia (yes, I really am an 86-year-old grandmother.
Surprise!), so forgive the antibiotics-addled ramblings this week. I hope I’ll be back with non-pharmaceutically-enhanced ramblings next week.

Artificial intelligence: Y’all just can’t get enough

Our most-read stories consistently continue to be about AI. No big surprise, perhaps, the AI hype cycle continues apace. This week there’s been a bunch of
stories about the seedy underbelly of AI, including how humans are part of the problem, continuing to trick AI systems into generating boobs and 9/11 memes. Oh,
humans. We spoke with investors to figure out whether the future of AI has hope for us beyond daft memes. (Spoiler alert: Yes.)
</item 76>

<item 77>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
I mean, the graphics were very impressive. It’s not the blocky kind of thing that you think of with Roblox, and so I can see where it’s going. But I guess right
now when you’re telling me that that demographic is growing the fastest, what are they doing on the platform? Because I don’t see the experiences that —

It’s surprising the amount of older people that play just a wide range of experiences and come to socialize. I was in Canada hanging out with some third cousin
at a family reunion, a 24-year-old guy who works on the railroad as an engineer, and he said, “Yeah, I’m really excited to meet you because all of the mechanics
at CN Railroad [Canadian National Railway] are playing Roblox.” And I said, “What is going on? That’s too good to be true.” And they’re like, “Yeah, we’re
playing Jailbreak, and we’re playing some of these experiences.” So they are playing these experiences.
</item 77>

<item 78>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
People have to take bigger bets to succeed, and it’s getting harder and harder. I wanted to get your take, as someone who I would argue has defined the iPad
kids generation, in what their relationship with games is going to be in the future as the model continues to change.

“We have nothing near a bull’s-eye on AAA gaming”

DB: Internally, we have nothing near a bull’s-eye on AAA gaming. Internally, there’s always a struggle to have all of our engineers working on midrange Android
phones as a primary, very difficult platform. So I think our focus is on performance, on midrange, low-end devices, rather than the high-end. Over time, you
could imagine even those low-end devices start to support more and more realism, and it becomes easier to deploy on the cloud, have an existing social network,
and those kinds of things. So there may be some natural evolution but definitely nothing deliberate on our part.

Jay Peters: Hi. Jay Peters with The Verge.
</item 78>

<item 79>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
A normal person in a rural town has dreams of becoming a master. As they come of age and spring approaches, it’s time for them to begin their journey to chase
that dream. After saying goodbye to their mother and hometown, adventure awaits. They open the front door and take their first steps into a world full of new
experiences and things to uncover.

That’s right: it’s time to enter the workforce!

The Pokémon that existed when Game Freak and series creator Satoshi Tajiri kick-started a phenomenon in 1996, and the one that premiered its first live-action
TV series in Japan with Pack Your Pocket With Adventure (Pocket ni Bouken o Tsumekonde, or PokéTsume for short) last month, are almost unrecognizable. Which
makes sense when you go from creating a game in a home office to a franchise more lucrative than the Marvel Cinematic Universe, Harry Potter, and Nintendo’s own
Mario combined.
</item 79>

<item 80>
One year later, ChatGPT is still alive and kicking (TechCrunch, 2023-11-30T14:10:43+00:00)
A Pew Research survey from August showed that only 18% of Americans have ever tried ChatGPT, and that most who’ve tried it use the chatbot for entertainment
purposes or answering one-off questions. Teens might not be using ChatGPT all that often, either (despite what some alarmist headlines imply), with one poll
finding that only two in five teenagers have used the tech in the last six months.

ChatGPT’s limitations might be to blame.

While undeniably capable, ChatGPT is far from perfect, owing to the way it was developed and “taught.” Trained to predict the likeliest next word — or likeliest
next parts of words — by observing billions of examples of text from around the web, ChatGPT sometimes “hallucinates,” or writes answers that sound plausible
but aren’t factually correct. (ChatGPT’s hallucinating tendencies got its answers banned from the Q&A site Stack Overflow and from at least one academic
conference — and accused of defamation.)
</item 80>

<item 81>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
This would also allow kids to enter the more conversational Q&A experience.

Plus, over the next few months, Alexa will also prompt kids on some occasions, asking if they want to hear something interesting about animals.

Unlike more traditional conversations with Alexa, the AI experience works two ways. That is, it’s not just kids asking Alexa a question and receiving a
response.

“One of the things we think is really cool about this paradigm is kids aren’t just asking Alexa questions and getting the answers — Alexa is now asking kids
questions,” says Venkataswamy. That is, Alexa could ask the kids a trivia question like “What’s the fastest animal on Earth?”

As any teacher will tell you, by having the kids try to think of the answer first, the answer will stick in their minds better when they hear the response.

“Right now it’s, it’s narrow. Alexa is asking kids trivia questions,” Venkataswamy continues. “But we want to continue expanding on that and making it more
interactive.”
</item 81>

<item 82>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
However, you don’t need a specific “Kids” device to use “Explore with Alexa.” The feature works on any device set to kids mode or any communal family device, if
parents have set up their kids’ voice ID.

Initially, “Explore with Alexa” will be available in English only but internationalization is further down the road.

It’s harder for Amazon to estimate when such an AI feature will become available at runtime for kids, though.

“I can’t give you a timeline, because we don’t have a concrete answer for what exactly we’re going to be doing yet, although we do have plans and experiments
we’re planning to look into,” Venkataswamy says. “I will say that in terms of our criteria for when we’re going to get there, we’re working closely with the
Family Trust team at Amazon that’s connected to a variety of research institutions in the U.S…we want to be able to get some confidence from external partners
that our approach is right,” he adds.
</item 82>

<item 83>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
I’ll talk about machine learning and then generative AI. I think that Amazon has been at the forefront of machine learning for decades now. As you can imagine,
early on with Jeff [Bezos], if you needed to predict where inventory needed to go, one person couldn’t do that. We’ve involved machine learning as part of that,
from the get-go. AWS has the Machine Learning Toolkit. Now that involves generative AI, and there’s over 100,000 businesses that are using that toolset today.
We’re seeing where it’s going. We have what we call Codewhisperer that will help us in our actual coding of the robotic systems.

Real language?

Exactly right. If you’re trying to do this procedure or routine, it suggests you can write your subroutine this way. Cut and paste it. Very straightforward,
very easy. It helps with the overall productivity. In robotics, generative AI has a lot of promise.
</item 83>

<item 84>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
It’s exciting to think about the capabilities of generative AI, and I don’t want to get ahead of ourselves. We always think in practical real-world examples
inside of Amazon Robotics. But we’re so far pretty interested, particularly if we give primitives to our systems and then allow generative AI to stitch those
together in ways that can make those real-time decisions. That has proven very useful, both in our mobility and manipulation solutions.

Around April, you announced that Agility would be one of the first recipients in the Industrial Innovation Fund. Is potential warehouse integration a piece of
making those investments?

The Innovation Fund is really about exploring what’s possible out there. It’s about understanding practical real-world examples as well. We are interested in
walking robots. I find that very interesting, the ability to move on different terrains is interesting. We’re also interested in what works — and frankly what
doesn’t work — about it. The humanoid form is really interesting.
</item 84>

<item 85>
Discord’s latest teen safety blitz starts with content filters and automated warnings (Engadget, 2023-10-19T15:00:31+00:00)
“We believe people, especially teens, have the capacity to grow.”

Separately, Discord announced a slew of new features and enhancements slated to arrive either in the near future or down the line. To start, the platform’s
in-app shop, which Discord began testing last month with Nitro subscribers, will soon be available to all users. The marketplace features digital items people
can use to decorate their avatars and profiles. Discord will offer store discounts to Nitro members, as part of a new perk for signing up.

Discord

This week, the company will also start a broad roll-out of a feature called Remix. It allows users to edit an image directly within Discord’s mobile app and
share it with their friends and servers. The company spent much of the last year improving its Android and iOS clients. One recent update saw it improve app
launch times on both platforms.
</item 85>

<item 86>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
“But we want to continue expanding on that and making it more interactive.”

Eventually, Amazon wants to have this generative AI experience integrated at runtime for both kids and adults, but it knows it needs to proceed carefully,
especially with the former.

“We do want to integrate an LLM in runtime in a more protected way than we would integrate it for adults…However, this approach lets us iterate and figure out
the right ways to get both safe and delightful content outputted from the LLM for kids,” says Venkataswamy.

Amazon is also preparing to launch an AI-powered “Let’s Chat” Alexa experience for adults later this year, he says.

In terms of privacy, the company notes it’s not training its LLM on kids’ answers. In addition, the “Explore with Alexa” experience and any future LLM-backed
features will continue to follow the same data handling policies of “classic Alexa” (non-AI Alexa).
</item 86>

<item 87>
A provocative role for technologists in product innovation (TechCrunch, 2023-12-21T16:35:31+00:00)
For most technical leads and software developers, this is a mode inversion from our traditional tactical and direct interaction with technology. The context
switch from daily build-and-operate is challenging but is paramount to developing successful and innovative products. We are uniquely positioned to generate
strategic insights translated from dense technical minutiae that drive innovative business cases and product experiences.

A technology innovation must solve a business problem, such as improving operational efficiency, growing existing revenue streams, or generating new ones. The
problem space may be customer-facing (e.g., how can we deliver a new feature?) or internal-facing (e.g., how can we make a process more efficient?). The problem
is the paramount concern. The specific technologies or innovations used to solve the problem are often less critical. We cannot lose perspective of the business
needs; otherwise, the activities become too academic or a paid hobby.

An ordinary domestic analogy is hanging a picture. The hole size, bracket, or tools used to hang the picture are immaterial as long as the picture is on the
wall and straight.
</item 87>

<item 88>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
CLICK HERE TO SIGN UP FOR OUR HEALTH NEWSLETTER

"Kids' brains aren’t fully developed, so they aren’t able to sniff out who is safe on the other end of the chat or the game," she said.

"Kids are coerced into sending photos of themselves, often finding themselves victims of sextortion after they share the photos," the expert warned. "This leads
to shame, despair and fear of telling their parents."

Parents should vet and monitor all content accessed by their kids, Kelman advised.

Certain types of content are more harmful than others, noted Shelley Delayne, parent education director at Pinwheel in Austin, Texas, who was also not involved
in the study.

These include "attention-mining apps," adult images and interactions, user-generated content and "invisible influences" that can impact children's worldview,
she said.

"Take it slow and give them only what they need," Delayne recommended.
</item 88>

<item 89>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
More than 25 years since the original game’s release, multiple generations of kids have become adults under the watchful eyes of Pikachu and friends, and the
series has grown to encompass everything from anime and merchandise to card games and Hollywood blockbusters. Perhaps most surprisingly of all, with the growth
in popularity of trading card games like Pokémon in a postpandemic world and the record-breaking sales of the recent generation of titles despite quality
concerns, it only seems to get more popular by the year.

For a franchise to retain relevance for as long as Pokémon, it must evolve — and not just evolve but interweave its ideals into the fabric of daily life. Those
early generations of kids need to pass on their love of Pokémon like how Disney animated classics often serve as a formative childhood introduction to film.

Perhaps nothing encapsulates Pokémon’s successful transformation from video game to a way of life quite like PokéTsume.

PokéTsume. Image: TV Tokyo

But what even is PokéTsume?
</item 89>

<item 90>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
I think you made a prediction at RDC a couple of weeks ago about dating. You think people are going to be dating in Roblox.

It was really fun when we made this prediction because we were very careful on that slide. And then you saw the 17-plus people ID validated in 17-plus
experiences.

So parents don’t have a heart attack.

Yeah, yeah, yeah, given our history of safety and civility and the focus on that. But ultimately, what’s really interesting about the dating market, there’s
probably a third of the population that won’t go on Bumble or Tinder or Hinge or whatever just because of awkwardness. In an immersive 3D avatar-type
communication where you can be Shrek and I can be whoever I want to be, there’s actually a certain way to... I’ll be Donald Duck.

Okay. [Laughs]

There’s actually a little bit of a breakdown of the friction, of the fear of a video call, so I actually do believe that’ll happen.
</item 90>

<item 91>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
Why don’t we stitch those together in a meaningful way?

To help determine the best method for picking.

Exactly. That ultimately helps our designers determine and algorithmically prove that was the best method. The theme here is that generative AI has a lot of
promise, particularly in influencing our designers to make a better system.

I was recently speaking with Daniela Rus, and she was excited by the concept of using generative AI to literally design robots.

The dynamics of the robots, to literally move the robots — path planning to actually figure out how to get the right angles — generative AI is incredible at
that. We’re seeing a lot of promise with that today.

What about real-world problem-solving?

It’s another good example. I want to be careful on generative AI versus the machine learning systems that we have. We have what we call “flow” inside the
building. We have machine learning systems that understand what line needs what at what time and can help divert the right material flow to the right stations,
for example.
</item 91>

<item 92>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
“The way that we’ve integrated an LLM here is we use it to generate content at scale offline, and then go through a review process that includes both humans, as
well as AI, and then take that reviewed content and then put it into our experience,” he says.

In other words, kids aren’t using generative AI on the fly when conversing with Alexa, and the content is pre-reviewed and comes from a small dataset of just
animal facts and sources.

However, because the AI can generate tens of thousands of potential responses, not every answer can be reviewed by a human before being added to the experience.
To that end, Amazon is also using AI to help it review the materials it’s using for “Explore with Alexa.”
</item 92>

<item 93>
The best apps and tools for managing your money online (The Verge, 2023-11-12T13:00:00+00:00)
I want to know what you’re into right now as well! Email installer@theverge.com with your recommendations for anything and everything, and we’ll feature some of
our favorites here every week.

“There’s a website called RetroAchievements that adds trophies to old-school games. It’s a great excuse to go back and play games from your childhood or games
you never got around to playing.” – Nick

“Fluttermind, the Moonring dev, hasn’t ported the game to Mac yet, but I did discover some of their other games, and I’ve started to play Spellrazor. It’s a
very interesting haunted arcade game.” – Drake

“Just finished The Kids of Rutherford County, the new podcast from the Serial folks, and it was great. Reading Adam Grant’s new book, Hidden Potential. Not done
yet, but it’s excellent so far, especially for someone like me who struggles with imposter syndrome.” – Nick

“Castro, my favorite podcast app.
</item 93>

<item 94>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
You can get crowd feedback. There will someday be experiences where early designs are voted on. We’ve had things like that in a more simplistic way, and then
you can imagine almost predicting what types of designs from top designers would be welcomed. So I think it’s really big. Thank you.

Neil Shankar: Hi, my name is Neil Shankar. I’m a content creator. I have always thought of Roblox as largely a metaverse company. In fact, my introduction to
the metaverse concepts was from a series of essays that Matthew Ball wrote a few years ago that Roblox was largely the center of. Recently, I’ve become aware of
a brand marketing push, I believe by your sports division, to distance yourselves from metaverse connotations. Can you please tell us about that?

DB: I wouldn’t say that’s a distancing. We have evolved the terminology we’ve used. We’ve always used the term “human co-experience” or “bringing people
together.”
</item 94>

<item 95>
One year later, ChatGPT is still alive and kicking (TechCrunch, 2023-11-30T14:10:43+00:00)
Some of the initial GPTs — all created by OpenAI — include a Gen Z meme translator, a coloring book and sticker creator, a data visualizer, a board game
explainer and a creative writing coach. Now, ChatGPT can accomplish these tasks given carefully engineered prompts and foreknowledge. But purpose-built GPTs
drastically simplify things — and might just kill the cottage industry that emerged around creating and editing prompts to feed to ChatGPT.

GPTs introduce a level of personalization far beyond that ChatGPT offers today, and — once OpenAI sorts out its capacity issues — I expect we’ll see an
explosion of creativity there. Will ChatGPT be as visible as it once was after GPTs flood the marketplace? Perhaps not. But it won’t go away — it’ll simply
adapt and evolve, no doubt in ways not even its creators can anticipate.
</item 95>

<item 96>
Pokémon is no longer just a game — it’s a lifestyle (The Verge, 2023-11-23T18:00:00+00:00)
Pokémon Concierge. Image: Netflix

This was just the beginning. Since then, no fewer than six unique web series have been produced by various external partners from around the world, each set in
different regions within the world of Pokémon. The most recent of these, this summer’s Path to the Peak, was unique for taking place in the real world with a
focus on the experience of competing in the TCG. Meanwhile, the upcoming Netflix series Pokémon Concierge is another unique addition to this ever-expanding
animation portfolio, marking the franchise’s series debut in stop motion.

This is on top of a slew of one-off short films and music videos as well as a refocus of priorities for the long-running movie franchise.
</item 96>

<item 97>
Cell phone shocker as 97% of kids use their device during school hours and beyond, says study (FOX News - Health, 2023-10-01T09:05:26+00:00)
"Take it slow and give them only what they need," Delayne recommended.

"Delay the introduction of adult online spaces and social media to [age] 16 or older, and stay involved in their digital lives just as much as you are in their
physical life."

"We interpreted this data with assistance from an advisory council of young people to understand the nuanced relationships that young people develop with their
smartphones."

She also said, "Remember that just because a kid can tap around on a device and make it do stuff doesn't mean they have all the skills they need to be unharmed
by it."

In its report, Common Sense Media said it used "software to collect data from the smartphones of a diverse group of about 11- to 17-year-olds. We then
interpreted this data with assistance from an advisory council of young people to understand the nuanced relationships that young people develop with their
smartphones."
</item 97>

<item 98>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
That means the Alexa app will include a list of the questions asked by kids in the household (those with a kids’ profile) and the response Alexa provided. That
history can be stored or deleted either manually or automatically, depending on your settings.

Alongside the launch of “Explore with Alexa,” the new Echo Pop Kids speakers will also now be available for purchase, starting at $49.99 in the U.S.

The Echo Pop Kids will come in two new designs: Marvel’s Avengers and Disney Princess, which feature corresponding character themes. Kids can use the devices to
hear a greeting, fun fact or joke about an Avenger or Disney Princess, in keeping with the theme. Both also include six months of access to the Amazon Kids+
subscription service, which, in addition to “Explore with Alexa,” also offers a range of kid-friendly games, apps, books, videos and more, including custom
Alexa themes.

However, you don’t need a specific “Kids” device to use “Explore with Alexa.”
</item 98>

<item 99>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
And if you have, our thanks. Now, let’s get on with the news.

Most read

Altman backs teen entrepreneurs: Sam Altman is among the backers of an AI startup, founded by two teenagers, that’s aiming to assist businesses in automating
workflows in “previously unexplored” ways. Manish writes that Induced AI, founded this year, lets businesses input their back-office tasks in plain English and
converts the instructions to pseudo-code in real time.

Google unveils new hardware: This week was Google’s annual hardware event, where the search and consumer tech giant showed off what it’s been working on.
Christine wrote up a thorough roundup of the news, which included updates on the Pixel 8 and Pixel 8 Pro, Pixel Fold, Android 14, Pixel Buds, Google Assistant,
Bard, Pixel Watch 2 and other goodies.
</item 99>

<item 100>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
(Though, I found myself reaching for the volume rocker on my phone far more often. Habits are hard to break, especially if you often have your phone in hand
anyway.) On the right side, there are two action buttons that you can use to take or decline calls, put the device into pairing mode, or mute Alexa. If you
press the back action button twice, you can launch a personalized playlist on the music streaming service of your choice. For me, I’d think that’d be a list
full of K-pop and sad indie artists like Phoebe Bridgers and Mitski. Instead, the glasses played a list full of artists I didn’t know and songs that I would
never listen to.

Like I said, these are more headphones than smart glasses.

Alexa on your face

The main thing that’s supposed to set the Echo Frames apart is the fact that they have Alexa built in. My problem here is that Alexa has never been and still
isn’t a particularly good voice assistant when you’re on the go.
</item 100>
=== END ITEM id=1cbf26af80aad030 ===
