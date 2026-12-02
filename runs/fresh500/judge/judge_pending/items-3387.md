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

=== ITEM id=a8b721c051a103e9 ===
Gold sentences and facts:
Sentence 0: Plus, you need to make sure the Alexa app is always open and running in the background.
  Fact 0.0: Users need to make sure the Alexa app is always open and running in the background.
Sentence 1: Amazon’s Echo devices will now allow kids to have interactive conversations with an AI-powered Alexa via a new feature called “Explore with Alexa.” First announced in September, the addition to the Amazon Kids+ content subscription allows children to have kid-friendly conversations with Alexa, powered by generative AI, but in a protected fashion designed to ensure the experience remains safe and appropriate.
  Fact 1.0: Amazon's Echo devices will now allow kids to have interactive conversations with an AI-powered Alexa via a new feature called 'Explore with Alexa'.
  Fact 1.1: Explore with Alexa was first announced in September.
  Fact 1.2: Explore with Alexa is an addition to the Amazon Kids+ content subscription.
  Fact 1.3: Explore with Alexa allows children to have kid-friendly conversations with Alexa.
  Fact 1.4: Conversations in Explore with Alexa are powered by generative AI.
  Fact 1.5: Explore with Alexa is designed to be protected, to ensure the experience remains safe and appropriate.

Retrieved items:
<item 1>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
This is the LED capture indicator on the right side of the frame. It’s off in this picture. The camera is opposite, in front of the left hinge.

I’m not a camera expert, so I asked our resident camera expert Becca Farsace to weigh in. One thing Becca pointed out was the stabilization on the camera is
surprisingly good. While there’s some wobbliness, it doesn’t look like garbage, especially when viewed on a phone. Low-light performance was also better than I
anticipated. When you move from light to dark environments, you don’t really notice a massive drop in video quality. Color reproduction and details are also
solid in good lighting.

I appreciated taking phone-free, hands-free videos in my day-to-day life. I now have so many videos of Petey and Pablo being adorable that would have been
difficult to capture otherwise because both my cats get weird when they see my phone come out.
</item 1>

<item 2>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
It’s one of the best smart speakers you can get thanks to its orb-like design, surprisingly good sound quality for its size and handy Alexa integration. The
Dots can also act as Eero WiFi boosters, adding up to 1,000 square feet of coverage to your existing Eero system.

Amazon Echo Show 5

The latest Echo Show 5 is on sale for a record low of $40. The Show 5 has been one of the best smart displays available for quite some time, and it’ll be
particularly good for anyone who wants an Alexa-capable smart display that won’t take up a lot of space. It also makes for a good alarm clock thanks to its
sunrise alarm and tap-to-snooze features.

Amazon Kindle

The standard Kindle has dropped to $75 for October Prime Day. This model saw a lot of improvements when it was updated in 2022. Capacity was doubled to 16GB and
the screen resolution jumped up to 300 ppi for much clearer text.
</item 2>

<item 3>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
Nothing Ear Stick $ 59 $ 99 40 % off $ 59 $ 59 $ 99 40 % off Nothing’s delightful pair of earbuds are both balanced and fun, with an open-style design that
helps ensure you can always hear the world around you. $59 at Nothing

Best Amazon Echo deals

Amazon Echo Buds (second-gen and third-gen) deals

The 2021 edition of the Amazon Echo Buds are a great value. Amazon’s second-generation true wireless earbuds offer improved comfort and better noise
cancellation than their predecessor, along with a terrific passthrough mode that ensures you can always hear what’s going on around you. The $119.99 earbuds
also feature hands-free Alexa support and sound that’s remarkably satisfying, with more bass than the AirPods Pro and an appropriate amount of restraint when it
comes to the high end.

Earlier this year, Amazon also introduced the third-generation Echo Buds which are significantly cheaper at just $44.99.
</item 3>

<item 4>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
There’s no camera, no screen, and nothing to clue anyone in that you’re not just wearing ordinary glasses.

6 Verge Score Amazon Echo Frames Carrera Cruiser $ 314.99 The Good More stylish and more options

Improved battery life and audio

Can use with multiple devices The Bad Bass still isn’t great and audio leaks

Does less or sounds not as good as others in this category

Alexa still isn’t the best assistant when you’re on the go

Pricey for the category $315 at Amazon How we rate and review products

Amazon isn’t straying too far from that formula with these third-gen Echo Frames. The big thing now is that they’re lighter, the battery lasts longer, the bass
is more bassy, and they look a lot more stylish than previous iterations. I don’t think that’s enough to turn the Echo Frames into a must-have gadget — but it’s
a half-step in the right direction.

Strike a pose

It’s a big deal that Amazon’s latest Echo Frames look nicer than before.
</item 4>

<item 5>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The offers include the Echo Dot back at an all-time low of $23, the Echo Dot with Clock for $35 (a $25 discount), the standard Echo within $5 of its all-time
low at $55, the larger Echo Studio for $155 and the entry-level Echo Pop back at its Prime Day price of $18.

Of those, the Echo Dot and base Echo are likely your best bets — the former is the "best under $50" recommendation in our smart speaker buying guide, while the
latter is our "best under $100" pick. The Echo Studio is still decent if you want better audio quality, though it's harder to recommend when the Sonos Era 100
is also on sale, while the Echo Pop is essentially a weaker-sounding Echo Dot for only a few bucks less. But if you're building a smart home around Alexa, each
device offers similar functionality.

Amazon Echo Show Black Friday sale

Along those lines, most of Amazon's Echo Show smart displays are also discounted.
</item 5>

<item 6>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
I find myself reaching for it much less — or when I do, it’s for much more intentional purposes like reading, shopping, or watching a video. The past few weeks
with double tap have felt like a glimpse into a smartwatch future that’s independent of phones — devices that, instead of triaging notifications and calls,
handle them entirely.
</item 6>

<item 7>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
It doesn’t have Matter or energy monitoring, but that’s alright at this price. $18 at Amazon (two-pack, with on-page coupon)

Amazon Smart Plug $ 15 $ 25 40 % off $ 15 $ 15 $ 25 40 % off Amazon’s apt-titled Smart Plug doesn’t require a hub and lets you add Alexa functionality to any
outlet, allowing you to control a range of devices with just your voice. $15 at Amazon$15 at Best Buy

Amazon Echo Glow $ 17 $ 30 43 % off $ 17 $ 17 $ 30 43 % off The Amazon Echo Glow is a multicolored smart lamp for children, one that can cycle through colors
and function as an Alexa-enabled sleep timer if needed. $17 at Amazon

TP-Link’s RE315 Wi-Fi extender is on sale for just $24.99 ($25 off), matching its best price to date.
</item 7>

<item 8>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
I was pleasantly surprised that it didn’t trip up any of my Echo speakers. There is a feature where you can ask any Echo speaker you have to locate your Frames.
That’s nice, but at the same time, I doubt it’s something most people will frequently use. As a lifelong glasses wearer, mine are always either in a case or on
my nightstand because. I have a specific drawer for sunglasses. Plus, this feature relies on your glasses having a decent charge.

Speaking of charge, these held up well over the past week. My commute is around 60–80 minutes, depending how much the MTA wants to test me. I’ve gotten about
five hours of media playback and calls thus far and have about 30 percent battery left. Meanwhile, a roughly 50-minute call drained the battery about 20
percent. Charging from zero to 100 percent takes about 2.5 hours, though I’m not a big fan of the charging stand’s design.
</item 8>

<item 9>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
But we live in a different era now. People are wearing Quest 3 headsets to coffee shops. Every time I open TikTok, I see normal people and content creators
alike vlogging their lives. When I walk outside, people are having very private conversations out loud on FaceTime or through their AirPods. For better or
worse, the smartphone has made us all very comfortable with the idea that there are cameras everywhere.

Do you ever really know who’s filming you, with what, and when?

The problem is we don’t have the same social cues for smart glasses as we do phones. If you hold your phone up in a certain way, people know it means you’re
recording. If you hold your finger up to the temple of your glasses, you could be adjusting the fit. To address that, Meta added an LED capture light to the
original Ray-Ban Stories. Most people didn’t think it was enough.
</item 9>

<item 10>
A tale of two research institutes (TechCrunch, 2023-10-01T13:51:56+00:00)
That’s at the root of the research we shared from the institute last week. Noted senior research scientist Benjamin Burchfiel:

We’ve seen some big progress with the advent of [large language models], using them to impart this high level of cognitive intelligence into robots. If you have
a robot that picks up a thing, now instead of having to specify an object, you can tell it to pick up the can of Coke. Or you can tell it to pick up the shiny
object, or you can do the same thing and do it in French. That’s really great, but if you want a robot to plug in a USB device or pick up a tissue, those models
just don’t work. They’re really useful, but they don’t solve that part of the problem. We’re focused on filling in that missing piece, and the thing we’re
really excited about now is that we actually have a system and that the fundamentals are correct.
</item 10>

<item 11>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
When I replayed it, I could hear her trolling me from behind. Is it something you’ll make use of often? Probably not, but it’s fun nevertheless.

But is it really smart?

Not really. At least, not in the way you’ve probably envisioned smart glasses from sci-fi movies.

For example, the Meta AI and voice assistant? It’s nothing like Peter Parker issuing commands to EDITH via the smart aviators he got from Tony Stark in
Spider-Man: Far From Home. While the Meta assistant sounds very natural, it can’t do a whole lot of stuff yet, and it takes a hot second to process commands.
The most I used it for was taking photos and videos hands-free, listening to texts as they came in, as well as sending messages. But even here, the Meta
assistant got tripped up because my spouse apparently has multiple entries in my contact list.
</item 11>

<item 12>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
It was small and efficient, but it didn’t mesh well with the rest of my audio setup, especially on those sweltering summer days when I barely made it beyond the
confines of my own backyard.

A couple of years ago, however, I splurged on the Sonos Roam. The rugged, pint-sized device is on the pricier side when compared to other Bluetooth speakers,
but it produces solid sound for the size, offers wireless charging, and can automatically jump between my home Wi-Fi network and Bluetooth, a convenience I’ve
come to appreciate when strapping the speaker to my bike and heading out the door.

And while I might not be able to fire off my usual quips at Alexa when I take it into the backcountry — the Roam only supports voice commands when connected to
Wi-Fi — I certainly can still do it poolside with a drink in hand.
</item 12>

<item 13>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
It’s not hard to imagine other iterations down the line. GIF by Amelia Holowaty Krales / The Verge

It doesn’t always work that seamlessly. There are times when the primary action isn’t what I want to do, or eventually, I get to the point where I have to use
my other hand. (In the above example, once I ask Siri to open the app, I may have to scroll with the digital crown to reach the information I need.) But it’s
not hard to imagine future iterations of double tap can both scroll and select. Something that’s not quite as comprehensive as Assistive Touch but strikes a
finer balance between simplicity and customizability — without relying too much on Apple trying to figure out what it is you want to do.

Even now, with double tap’s existing limitations, I can do more while on the go and without my phone.
</item 13>

<item 14>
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
</item 14>

<item 15>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
It took me a hot second to figure out that you’re supposed to place them on the stand vertically so that the lenses are pointed straight up at the ceiling. The
way the stand is designed, I’d expected you’d plop them in horizontally. I missed the charging case of Meta’s smart glasses, which killed two birds with one
stone and was a much more elegant charging solution overall.

Pay more for less

If you’re a heavy Alexa user, I can see paying the $270 for the base model and maybe using FSA or HSA funds if you need prescription lenses. But while I like
the look of the Carrera Cruiser model, this is not nearly $400 worth of tech and style, especially not when the Ray-Ban Meta Smart Glasses start at $299 — a
mere $30 more than the cheapest Echo Frames. Those get you better build quality, a surprisingly good hands-free camera for photos and video, the ability to
livestream to Instagram, better audio quality, and a much better mic.
</item 15>

<item 16>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
But they can’t. Instead, they’re corralled into Meta’s services. It makes sense — Big Tech loves protecting its walled gardens — but from a broader adoption
perspective, this is silly. It’s one of the reasons Snap’s Spectacles never took off. Meta’s mostly lucky that Instagram is still popular with influencers.

Previous Next









1 / 6 Petey seconds before deciding to run amok. Previous Next









1 / 6 Petey seconds before deciding to run amok.

It’s also easy to import photos and videos from the glasses to your phone, even if you’re on the go. The glasses have their own local Wi-Fi network, and your
phone just needs to connect to it with the Meta View app open. It can be a little slow if you have a lot of footage, but even then, it’s not too bad. For
example, yesterday, I imported 143 videos and photos.
</item 16>

<item 17>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
Amazon made a number of announcements on the robotics front this year. At the top of the list was a pair of news items revolving around the Prime Air service.
Starting this year, customers in College Station, Texas, will be able to get medications from Amazon Pharmacy delivered via drone.

Next year, the service will launch in a third U.S. city, as well as yet-to-be-named spots in the U.K. and Germany. The service had its share of ups and downs
over the years (so to speak), including layoffs in 2020 and company-wide job cuts earlier this year. Amazon is, understandably, approaching the project with
baby steps. It’s currently limited to one city in Texas and another in California.

Aside from difficulties scaling, there’s also a whole bunch of regulation to contend with. Amazon has worked with local and national governing bodies to ensure
the same day delivery service complies.
</item 17>

<item 18>
6 VCs explain how startups can capture and defend marketshare in the AI era (TechCrunch, 2023-10-13T20:01:40+00:00)
You cannot escape conversations about AI no matter how far or fast you run. Hyperbole abounds around what current AI tech will be able to do (revolutionize
every industry!) and what current AI tech will be able to do (take over the world!). Closer to the ground, TechCrunch+ is working to understand where startups
might find footholds in the market by levering large language models (LLMs), a recent and impactful new method of creating artificially intelligent software.

How AI will play in startup land is not a new topic of conversation. A few years back, one venture firm asked how AI-focused startups would monetize and whether
they would suffer from impaired margins due to costs relating to running models on behalf of customers. That conversation died down, only to come roaring back
in recent quarters as it became clear that while LLM technology is quickly advancing, it’s hardly cheap to run in its present form.

But costs are only one area where we have unanswered questions.
</item 18>

<item 19>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
It’s fine at answering odd queries, setting timers, and telling you the weather — but it’s much better at controlling your smart home than replacing Siri or
Assistant.

It’s not that you can’t do things. You can now use this to make non-Alexa calls and, if you have an Android phone, reply to text messages. Directions are also
possible, but it’s clunky. Alexa told me I’d get a notification on my phone to start... but that meant tweaking my notification settings to a less preferred
option. When I did get it working, it suggested I go to Bowling Green in Kentucky instead of the Manhattan train station five minutes away. Most things are
still just easier (and faster) on my phone. As a result, I didn’t have a lot of reasons to actually use Alexa on these glasses. That was only exacerbated by the
fact that I had a pair of sunglasses instead of regular glasses.

It relies on your phone for a connection, and that’s a pro and a con.
</item 19>

<item 20>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
A co-worker told me they bought a pair of these glasses partly because if someone tries to murder them while walking the dog, they can grab footage of their
potential assailant.

I have no real answers here. If everyone had a pair of these tomorrow, would I start to treat people wearing Wayfarers differently? A part of me wishes that I’d
be the wary privacy stalwart. But the depressing reality is I already live like everything in my life is surveilled. What do a few hundred extra smart glasses
cameras matter?

A turning point

I’ll say it again. Meta isn’t reinventing smart glasses. What it’s done is nail the execution. Culturally, I also think the timing is ripe. We’re more
desensitized than ever to surveillance, and a lot of us are trying to look less at phone screens. If smartwatches can field notifications, then maybe smart
glasses can replace the camera and take calls in scenarios where phones aren’t ideal.
</item 20>

<item 21>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
The recently updated Echo Show 8, for one, is on sale for a new low of $105, while the smaller 5.5-inch Echo Show 5 is back down to an all-time low of $40.
Those two typically retail for $150 and $70, respectively. Again, both devices come bundled with a free LED smart bulb. You can also get an Echo Show 5 with a
Ring Video Doorbell for $65.

The Echo Show 8 is the top Alexa pick in our guide to the best smart displays; compared to the Echo Show 5, it packs a better screen, richer speakers and a much
sharper camera for video calls. But if you want something closer to a smart alarm clock for your nightstand, the smaller display still delivers most of the same
Alexa smarts. If you want a larger panel, the rotating 10.1-inch Echo Show 10 is $90 off at $160 as well.
</item 21>

<item 22>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
$130 at Amazon

Smart speakers and displays

Echo smart speaker (fourth-gen) $ 55 $ 100 45 % off $ 55 $ 55 $ 100 45 % off The best Amazon Alexa smart speaker, thanks to its excellent sound, nice design,
and built-in smart home hub, the Echo (fourth-gen) is a great way to get started with the smart home. Along with being a smart speaker it’s also a Matter
controller, Thread border router, and Zigbee bridge, so it can connect all your gadgets to your smart home. $55 at Amazon

Smart lighting, locks, and more

TP-Link Tapo L930-5 smart light strip $ 35 $ 50 30 % off $ 35 $ 35 $ 50 30 % off A great price for a great smart light strip that works with every smart home
platform including Apple Home.
</item 22>

<item 23>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
That lack of choice is also apparent in third-party apps. My email app lets me double-tap to start a quick reply using Siri, but even in 2023, I am not
dictating my emails. Apps like Spotify and Pocket Casts don’t work with double tap, either. Most third-party apps that do work with double tap just let you
dismiss notifications. That’s helpful but still limiting.

With watchOS 10, apps like Fitness and Weather have been redesigned to be more glanceable. Instead of one long screen that you scroll endlessly through,
information is divided into more digestible chunks. You still scroll, but there’s less of it. This is great, except I often want to use double tap to navigate
through menus instead of the digital crown. And I can’t.

You can scroll through the new widget Smart Stack, but if I want to select a widget and open it, I still have to use my other hand.
</item 23>

<item 24>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Battery-boosting software tech: Tim covers Breathe Battery Technologies, a startup that’s developed a bit of software that can be slipped into just about any
lithium-ion battery in use today — endowing it with either faster charging speeds or greater longevity.

What lies beyond ChatGPT: Anna surveyed 10 investors about the future of AI and what they believe might be the next big thing. Among other topics, they touched
on where startups still stand a chance, where oligopoly dynamics and first-mover advantages are shaping up and the value of proprietary data.
</item 24>

<item 25>
Beeper Mini is back in operation after Apple’s attempt to shut it down (TechCrunch, 2023-12-11T18:08:48+00:00)
That means users will have to sign in with an Apple ID. The startup says it’s working to address this too.

It has also decided to make Beeper Mini free for the time being, given how “chaotic” things have been over the past few days. “As soon as things stabilize (we
hope they will), we’ll look at turning on subscriptions again,” the blog post reads.

Although Beeper did not have its app reviewed by an independent third-party security firm before launch, it’s challenging Apple to put it to the test.

“If Apple doubts the security and privacy of our app, we’re willing to share the entire Beeper Mini codebase with a mutually agreed upon 3rd party security
research firm,” the blog post stated. Asked if they would run an audit without Apple’s participation, Migicovsky tells us he wants Apple to agree on the firm
first.
</item 25>

<item 26>
CEO David Baszucki’s mission to make Roblox a billion-player platform (The Verge, 2023-10-12T14:01:00+00:00)
It’s just impossible to have that much content. So that content needs to come to the device in a very unique architecture where there’s very low latency,
there’s a lot of local 3D simulation, but at the same time, on the cloud, that content needs to load and connect very fast. And I think this architectural
inevitability of a 3D connection platform where we can go everywhere instantly is maybe what you’re thinking about or referring to. I would say, Apple, these
platforms, are very aware of this inevitable architecture for 3D and are actually very big supporters of it.

Andrew Melnizek: Hey. Andrew with The Verge. Last week, we saw some leaked internal emails from Microsoft’s Xbox CEO Phil Spencer, and he talked about the
future of AAA game publishing and development. It’s just really expensive. People have to take bigger bets to succeed, and it’s getting harder and harder.
</item 26>

<item 27>
The best Prime Day deals on headphones for October 2023 (Engadget, 2023-10-10T20:47:12+00:00)
Just don’t expect much in the way of deep sub-bass response.

Other Prime Day wireless headphone deals

Amazon Echo Buds (2023)

Amazon Echo Buds (2023) $35 $50 Save $15 See at Amazon

Prime members can get the latest Amazon Echo Buds for $35, which is $15 off and an all-time low. This is another pick in our guide to the best budget wireless
earbuds. Specifically, the Echo Buds should appeal to those who prefer a more open design, one that lets in outside noise but doesn’t insert directly into your
ear canal. They can sound solid for the price with a bit of EQ tweaking, and they support features we don’t often see for less than $50, such as wear detection
and multipoint connectivity. They also have Alexa baked in, natch.
</item 27>

<item 28>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
The chip behind double tap

Double tap technically isn’t a new gesture so much. In 2021, Apple introduced Assistive Touch, an accessibility feature designed for people with limb
differences or mobility issues. The idea was to give these folks a way to navigate through menus and control the Apple Watch without needing a second hand.

On the surface, it can seem like double tap is a rebadged version of Assistive Touch. That’s led to understandable confusion as to how the two features differ —
and why double tap isn’t available on older Apple Watches that support Assistive Touch (Series 4 or later, including the first-gen SE and Ultra).

The short answer is that the Apple Watch Series 9 and Ultra 2 have a more powerful chip. Specifically, the new S9 features four neural engines for machine
learning, which is what powers double tap. On older watches, Assistive Touch was run on the main CPU. But is that distinction really enough to make a
difference?
</item 28>

<item 29>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
The purpose of the Amazon Echo Frames is obvious: to provide quick access to Alexa no matter where you are because it’s on your face. But generally speaking,
that’s not why anyone wants smart glasses, let alone a pair that costs $389.99 like the Carrera Cruiser model I’ve been wearing for the past week.

For better or worse, most people’s vision of smart glasses is informed by Tony Stark, James Bond, and other iconic sci-fi and spy movie characters: sleek,
discreet devices that have some sort of hidden mixed reality display or the ability to capture the world around you. The original Google Glass cemented that
image, while successors like the Snap Spectacles and the Ray-Ban Meta Smart Glasses have leaned heavily into content creation. But the Echo Frames hasn’t really
ever been quite that ambitious. Like the Bose Frames, Amazon’s approach to smart glasses has primarily been as a pair of open-ear headphones that you can take
calls on, listen to music with, and ask the occasional Alexa query.
</item 29>

<item 30>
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
</item 30>

<item 31>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
If I want to select a widget, I can customize it to do that, but it only ever selects the top widget. You have to just trust that Apple’s algorithms will
surface the right widget.

Customizability is currently limited to music playback and the smart stack. Photo by Amelia Holowaty Krales / The Verge The double tap glyph lets you know when
you can and can’t use the gesture to control an action. Photo by Amelia Holowaty Krales / The Verge

Multitasking is another area where double tap can fall short. If I want to pause a timer but have navigated away from that app, I have to either use my other
hand or use Siri. Otherwise, I can wait for the timer to go off and use double tap to end the timer.

More customization would be the obvious answer, but it’s one that Apple was wary of for this first iteration of double tap.
</item 31>

<item 32>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
But is that distinction really enough to make a difference?

The double tap algorithm has to be able to sort through a lot of noisy data to detect when you are — and aren’t — making the gesture. GIF by Amelia Holowaty
Krales / The Verge

Yes, according to David Clark, senior director of Apple Watch software engineering. “Because we’re on a purpose-built part of the processor, we’re not
contending with all the other things the CPU is doing at any given time,” says Clark. The result is the Series 9 and Ultra 2 are 15 percent more accurate at
detecting the double tap gesture, and the feature itself is much less power intensive.

I wouldn’t blame anyone for feeling skeptical. But there is an absurd amount of data that needs to be processed for double tap to work. At the most basic level,
the algorithm that detects the double tap gesture is trained on data from the accelerometer, gyroscope, and optical heart rate sensor collected from the wrist.
</item 32>

<item 33>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
This means we can list items for sale on Amazon.com more quickly, benefiting both sellers and customers. When orders are placed, Sequoia also reduces the time
it takes to process an order through a fulfillment center by up to 25%, which improves our shipping predictability and increases the number of goods we can
offer for Same-Day or Next-Day shipping. Obviously this is all a matter of reducing delivery times — also the driving factor in the company’s Prime Air
investments. The company has already set next- and same-day delivery expectations in many areas, so one wonders when we arrive at the point where any additional
time savings becomes effectively negligible. I suspect if you were to put the question to Amazon, they would say “never.”

I didn’t get to that specific question during my time with Amazon Robotics chief technologist, Tye Brady. Instead, our conversation primarily focused on three
important (I think) topics. The first is the company’s pilots with Agility’s Digit systems.
</item 33>

<item 34>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
However, you don’t need a specific “Kids” device to use “Explore with Alexa.” The feature works on any device set to kids mode or any communal family device, if
parents have set up their kids’ voice ID.

Initially, “Explore with Alexa” will be available in English only but internationalization is further down the road.

It’s harder for Amazon to estimate when such an AI feature will become available at runtime for kids, though.

“I can’t give you a timeline, because we don’t have a concrete answer for what exactly we’re going to be doing yet, although we do have plans and experiments
we’re planning to look into,” Venkataswamy says. “I will say that in terms of our criteria for when we’re going to get there, we’re working closely with the
Family Trust team at Amazon that’s connected to a variety of research institutions in the U.S…we want to be able to get some confidence from external partners
that our approach is right,” he adds.
</item 34>

<item 35>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
There are speakers and microphones in the left-hand arm as well. This tiny toggle in the hinge also cuts Bluetooth and the camera if you don’t need it.

Calls are another story. These glasses trump the majority of smart glasses I’ve tested. I’ve taken a few calls from my spouse while on the go in loud
environments. I had no trouble hearing them, and they had zero issues hearing me (provided I had good cell service). That’s likely because there are now five
mics, one of which is in the nose pad. It made me sound clear in all my videos — almost like I was the main character in a first-person video game.

Tapping once on the right side starts or pauses your audio. Sliding forward or back controls volume. Tapping twice opens up Spotify favorites.

The lenses you pick can impact whether you want to use these as headphone alternatives. Because Meta sent me a pair of sunglasses, it was tough to see how well
these would fare in my usual workday.
</item 35>

<item 36>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
Style is one of the most underrated criteria for smart glasses, and put simply, you’re just not going to wear something that makes you look like a dweeb.
Everyone’s face and vision is different, and a successful pair of smart glasses is going to account for that by offering a wide range of styles, colors, and
fits.

It’s a vibe.

With the third-gen Echo Frames, you can choose between clear, prescription, blue light filtering, and sunglass lenses. They also come in multiple shapes,
including round, cat eye, square, rectangle, and “modern” rectangle. These start at $269.99 for the most basic clear lenses, $299.99 for blue light filtering
lenses, and $329.99 for sunglasses.

These are all subtler options, but if you like a flashier style, Amazon is also continuing its partnership with Carrera. That extra pizzazz comes with a heftier
price tag. The Cruiser (the one I have) and Sprinter model will both set you back $389.99.
</item 36>

<item 37>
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
</item 37>

<item 38>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
The smart screen responds to Alexa commands that are particularly handy when your hands are full, like asking for measurement conversions mid-cooking, checking
the weather mid-rushing out the door, or turning off your smart lights with a sleeping kid in hand. Plus, it's got a 5.5-inch screen and better sound than its
predecessor, making it perfect for watching videos or video calling friends and family.

More Amazon device and service deals

Amazon services

Audible Premium Plus — $5.95/month $14.95/month for four months (save $9/month; new customers only; get an additional $20 Audible credit)

Echo Buds

Echo smart displays

Echo smart speakers

Fire tablets

Fire TVs

Note: All Fire TVs come with a free 6-month subscription to MGM+ (a $35.94 value).
</item 38>

<item 39>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
But given Amazon’s immense resources, you’re able to build factories, ground up.

That’s a good observation. The Sequoia system that you see is actually built for the height of our prior Kiva pods. If we wanted to retrofit buildings, we have
that capability. We can containerize that building to bring the safety and productivity benefits to existing sites. We can retrofit brownfields that we’ve
already built with the Sequoia system. We have greenfield and brownfield. Not everything is a greenfield.

750,000 is a lot of robots.

All manufactured by Amazon and built in the state of Massachusetts.

Do you break those numbers down further?

Those are just the AMRs. We also have a fleet of robots that sort packages. We have a fleet of robots that manipulate packages, like our Robin fleet that’s
inducted more than 2 billion packages.

You mentioned mobile manipulation earlier. Where is your team with that concept?

It’s super exciting.
</item 39>

<item 40>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
Amazon’s Echo devices will now allow kids to have interactive conversations with an AI-powered Alexa via a new feature called “Explore with Alexa.” First
announced in September, the addition to the Amazon Kids+ content subscription allows children to have kid-friendly conversations with Alexa, powered by
generative AI, but in a protected fashion designed to ensure the experience remains safe and appropriate.

Though there are already some AI experiences that cater to younger users, like the AI chatbots from Character.ai and other companies, including Meta, Amazon is
among the first to specifically look to generative AI to develop a conversational experience for kids under the age of 13.

That also comes with constraints, however, as generative AI can be led astray or “hallucinate” answers, while kids could ask inappropriate questions. To address
these potential problems, Amazon has put guardrails into place around its use of gen AI for kids.
</item 40>

<item 41>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
(This is both for the case itself when it’s empty and for the glasses when they’re in there.) Charging is quick, too. The other day, I went from 15 percent
battery after three hours of heavy use to 100 percent in less than an hour. I’ve also had these for a whole week, and aside from the initial charge, I haven’t
had to plug in the case whatsoever. You do end up charging the frames multiple times a day because where else are you going to put them when they’re not in use
if not the case?

Headphone replacement?

The nice thing about these glasses is you don’t have to use the camera at all. They’re also a viable replacement for your headphones. Unlike the camera, the
audio features works like any other Bluetooth headset in terms of what apps you can use, though there is one built-in Spotify integration you can enable.

You control the audio with a gesture control area on the right arm, just under the capture button.
</item 41>

<item 42>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
I know multiple people who have already bought these.

7 Verge Score Ray-Ban Meta Smart Glasses $ 299 The Good Improved photo, video, and audio quality

You sound good on calls!

Stylish, with many options for frames and lenses

Importing photos and videos is easy

Charging case design is also much better The Bad Voice assistant is a lil slow

Cool AI features not available yet

LED privacy indicator still too subtle

Battery life improved but could be better $299 at Amazon$299 at Best Buy How we rate and review products

I get why. These glasses look good. They officially come in 150 style variations across two frame styles, seven colors, and multiple lens options (including
color, prescription, and transitions). The camera has been upgraded from 5MP to 12MP. Photo resolution has improved to 3024 x 4032 pixels, while videos are now
1080p at 30 frames per second. There are now five mics instead of one, so you sound better on calls.
</item 42>

<item 43>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
For starters, the Alexa Kids science team narrowed down the new experience, which leverages Alexa’s LLM (large language model) technology, to include only
kid-friendly fun facts and trivia questions. Initially, the content will come from just two partners, the World Wildlife Fund and A-Z animals. In time, the team
would like to expand the AI to include other areas of interest to kids, like space, music, video games and sports.

In addition, and perhaps most importantly, the generative AI experience is not happening in real time on the device.

“We want to go slow and be intentional and be measured with how we’re introducing this new tech, as well as any new tech for kids, which is why we’re not just
hooking the experience up to an LLM at runtime and kind of letting kids go at it,” explains Arjun Venkataswamy, senior product manager for Alexa Kids, in an
interview with TechCrunch.
</item 43>

<item 44>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
It relies on your phone for a connection, and that’s a pro and a con. So long as you have a stable Bluetooth connection and your phone has signal, you can use
Alexa reliably while on the go. On the flip side, you don’t have much offline usability on that front. Plus, you need to make sure the Alexa app is always open
and running in the background.

It says to just ask Alexa, but I didn’t find much to ask beyond the weather and timers.

Even so, it’s just weird to say “Alexa” in public. (You can change the wake word to Echo if that feels better, but for me, it did not.) This is an issue I have
with nearly every pair of smart glasses with some kind of voice assistant. Earbuds are a visual and cultural signal that we all implicitly understand. If I’m
talking to midair with AirPods in, you can be confident I’m on a call.
</item 44>

<item 45>
Beeper Mini is back in operation after Apple’s attempt to shut it down (TechCrunch, 2023-12-11T18:08:48+00:00)
Senator Elizabeth Warren (D-Mass.) shamed Apple for its intervention in a post on X, formerly Twitter, saying “Green bubble texts are less secure. So why would
Apple block a new app allowing Android users to chat with iPhone users on iMessage? Big Tech executives are protecting profits by squashing competitors.
Chatting between different platforms should be easy and secure,” she wrote.

On Monday, Beeper announced on its blog that it has updated the Beeper Mini app to fix the issue that “caused messages not to be sent or received.” It hasn’t
said exactly how it’s made that happen, but notes that the security of Beeper Mini remains unchanged — promising it still includes local, end-to-end encryption
as previously described. Migicovsky told TechCrunch he can’t share anything on that topic beyond what’s already in the blog post.

Though Beeper Mini is running again, there is a caveat: phone number registration isn’t yet working. That means users will have to sign in with an Apple ID.
</item 45>

<item 46>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
1 / 6 Curtain bangs are the enemy with these smart galsses.

Speaking of which, livestreaming was hard to test organically, mainly because none of my Instagram followers expect me to livestream. What I can say is that a
glasses icon pops up automatically on the livestream screen in Facebook or Instagram. (Though, let’s be real — most content creators aren’t livestreaming to
Facebook.) You can either tap the icon or double-click the capture button to seamlessly switch views between your phone camera and glasses. There’s a teeny lag
between what you see versus what gets livestreamed, but nothing egregious.

Livestreaming is an example where Meta sort of shot itself in the foot as far as content creation goes. I have no doubt some streamers would love this if they
could use this on TikTok or Twitch. But they can’t. Instead, they’re corralled into Meta’s services.
</item 46>

<item 47>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
Another thing for content creators to consider is battery life. If you use these lightly, you can get five, maybe six hours on a single charge. If you’re taking
a ton of video and photos, that’s going to dwindle to three or four hours. Using the glasses as headphones in my 70-minute commute drained the battery by about
18 to 20 percent. I doubt this will trouble casual users, seeing as these are still a functional pair of glasses if the battery’s dead. But power users — folks
who want to get through a whole day of meetings while using these as headphone replacements — may find this annoying.

There are a few mitigating factors. The charging case is a lot slimmer than the previous version, and it is easy to stash in a fanny pack, purse, and backpack.
It charges via USB-C, and there’s a new indicator LED button that turns orange while charging and green when everything is full.
</item 47>

<item 48>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
Me talking to myself with no phone or AirPods in sight got me some odd looks from strangers — and confused looks from some of my friends.

In terms of notifications, I like that you have some control over when you get notified. There’s a VIP Filter you can curate so that only select apps and
contacts will notify you. The glasses will play a sound whenever you get a notification, and then you can pull your phone out to check. It won’t read your
texts, but I appreciate that. I don’t love it when Siri takes 10 years to read out the URL to a funny link my friends send me, for instance. It does mean you
have to be ruthless when setting up your VIP list, however.

You can set a VIP Filter to curate your notifications, but it’s best to be ruthless here since you only hear a ping.

For testing purposes, I did try issuing a few Alexa commands while I had these at home. I was pleasantly surprised that it didn’t trip up any of my Echo
speakers.
</item 48>

<item 49>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
Apple says that while the double tap gesture evolved out of Assistive Touch, it requires the computing power of the S9 SiP. Photo by Amelia Holowaty Krales /
The Verge

If you know anything about wearable sensors, that’s not as simple as it sounds. Wrist data is incredibly tricky to work with because there’s a lot of noise in
the signal. On top of calculating how light reflects off of blood pumping through your veins, smartwatch algorithms have to account for your arm (plus muscles,
veins, and tendons) physically moving around during different activities like walking, running, and gesticulating. Another challenge is no two people have the
exact same body. Differences in wrist size and limb length have to be taken into consideration.

Ironically, the years that Apple put into improving heart rate helped cut through that noise. According to Clark, “the gaps in reliable signals for heart rate”
were what his team used to confirm subtler motions like the double tap gesture.
</item 49>

<item 50>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
He found the iMac to be lacking and not necessarily worth the upgrade from the 2021 model, excepting the M3 chip, which brings “impressive” performance gains
over the already-powerful M1. As for the M3 Max MacBook Pro, Brian reports that, at $2,500 (plus some pricey add-ons), it successfully splits the difference
between the Mac Studio and MacBook Air.

Mozilla bets on a decentralized future: Sarah spoke with Mozilla senior director of content Carolyn O’Hara, who outlined Mozilla’s strategy where it concerns
the “fediverse” — a collection of decentralized social networking applications, like Mastodon, that communicate with one another over the ActivityPub protocol.
The idea, O’Hara said, is to rethink social networking from the ground up.
</item 50>

<item 51>
X plans to use payment, phone and ID verification to stop bots, in addition to the new $1/yr fee (TechCrunch, 2023-10-18T17:33:48+00:00)
A report this week from market intelligence firm Similarweb, for example, found that X’s web traffic and monthly active users on mobile had declined
post-acquisition.

Users today have far more options for microblogging and public discourse, thanks to products from Twitter-like startups and tech companies such as Spill,
Bluesky, Pebble, Countersocial, Spoutible, Hive and the open source platform Mastodon, as well as efforts from tech giants, like Meta’s new app Threads. Few of
the other social apps currently charge a fee, unless it’s for premium features, like some of the third-party Mastodon apps do.

In addition to presenting friction at sign-up, other critics have argued a fee could exclude genuine users and increase the digital divide.
</item 51>

<item 52>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
The idea, O’Hara said, is to rethink social networking from the ground up.

Ford shutters SaaS app for field work: Ford has shut down VIIZR, a software-as-a-service company that, along with Salesforce, built an app to help tradespeople
like plumbers, locksmiths and electricians to schedule field appointments, send invoices and manage customers, Kirsten reports. VIIZR, which was announced in
December 2021, was a separate company majority owned by Ford, with Salesforce as a minority investor.

Apple bets on generative AI: Apple CEO Tim Cook pushed back against the notion that the company was behind in AI on Apple’s Q4 earnings call with investors, as
he highlighted technology developments that Apple had made recently that “would not be possible without AI.” Cook also said that Apple was working on generative
AI technologies, lending credence to reports suggesting the company is on track to spend $1 billion per year on developing generative AI products.
</item 52>

<item 53>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
It’s clear looking at your progress on projects like Proteus that the goal is to move automation outside the cage.

We’re moving outside the cage. What we can see with those investments is in 2022, as compared to manual buildings, we’ve reduced the recordable injury rate by
15%.

With these sorts of deals like Agility, do you buy a number of robots outright for the testing? Are you leasing them?

There’s no one-size-fits-all. We do a case-by-case basis. [Amazon declined to comment further on the arrangement.]

One of the big appeals of bipedal robots is their ability to operate in brownfield settings, but Amazon doesn’t really have that problem.

Our interest in systems like Agility is in the bipedal nature. The walking nature of that. Whether it’s two legs, four legs, or it’s rolling on wheels. If it
performs that mobility function, we have interest, because we know that we need to move goods.
</item 53>

<item 54>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
The other thing I didn’t love about the Cruiser glasses was the build quality. While they look high fashion, they feel plasticky in my hands and not befitting
of their nearly $400 price tag.

Forget the bass

As I said, these are less smart glasses than they are a pair of open-ear headphones. On that front, the Echo Frames are alright for the category but are nothing
mind-blowing.

Bass is purportedly three times better on the new Echo Frames, but they’re still not going to bring the thump of even standard AirPods. I’ve been listening to a
lot of Stray Kids lately, and Felix’s TikTok-breaking rumbly baritone is absolutely lost on these. In God’s Menu, the song’s famous “cookin’ like a chef I’m a
5-star Michelin” line is reduced to zero-star Michelin. On a loud train, I couldn’t even hear it despite turning the volume up to the max.
</item 54>

<item 55>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
There’s a scene where Eggsy takes a call through the glasses during an important dinner. To everyone else, he looked like a dapper gent with some snazzy frames
about to eat some fancy food. But because of his glasses, Eggsy was able to hear (and see) things they couldn’t. My experience wasn’t exactly the same. (I had
no imminent bombs to defuse.) But the point is I spent a lot of time wearing these in public doing and listening to things that people looking straight at me
weren’t aware of. It doesn’t get more incognito than that.

That comes with pros and cons. I’ll get to privacy in a bit, but if you’re worried about looking like a total jabroni, like this pic of me wearing the Bose
Frames Tempo, fear not.

In the name of content creation

I have my priorities straight. As soon as I unboxed and paired these glasses, the first thing I did was take a photo and a video of my cats Petey and Pablo.
</item 55>

<item 56>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
That means the Alexa app will include a list of the questions asked by kids in the household (those with a kids’ profile) and the response Alexa provided. That
history can be stored or deleted either manually or automatically, depending on your settings.

Alongside the launch of “Explore with Alexa,” the new Echo Pop Kids speakers will also now be available for purchase, starting at $49.99 in the U.S.

The Echo Pop Kids will come in two new designs: Marvel’s Avengers and Disney Princess, which feature corresponding character themes. Kids can use the devices to
hear a greeting, fun fact or joke about an Avenger or Disney Princess, in keeping with the theme. Both also include six months of access to the Amazon Kids+
subscription service, which, in addition to “Explore with Alexa,” also offers a range of kid-friendly games, apps, books, videos and more, including custom
Alexa themes.

However, you don’t need a specific “Kids” device to use “Explore with Alexa.”
</item 56>

<item 57>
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
</item 57>

<item 58>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
“Reliability also means that when you’re doing things that are almost like a tap, or a double tap, that we’re not erroneously triggering the gesture.”

“Reliability means that when you do the gesture, we’re able to detect it,” Clark says. “Reliability also means that when you’re doing things that are almost
like a tap, or a double tap, that we’re not erroneously triggering the gesture. We got to make sure we’re able to detect the right thing through by tuning these
things with the right scenarios.”

Meaning, the algorithm also has to be able to differentiate when someone is in motion, the type of activities they’re doing, and what other features they may be
using on the watch at a given point in time. Streaming music or taking calls might seem unrelated to double tap, but the algorithm must be able to account for
the noise introduced by subsystems like LTE and Bluetooth. That’s harder to do well when everything is done on the main CPU.
</item 58>

<item 59>
Here are the best deals on headphones and wireless earbuds we could find (The Verge, 2023-12-07T22:32:23+00:00)
They lack noise cancellation but feature a lightweight, open-ear design that should feel more comfortable.

The second-gen Amazon Echo Buds are on sale at Amazon and Best Buy with the wired charging case for $64.99 ($54 off). The same Echo Buds with a wireless
charging case is $85.99 (also $55 off) at Amazon. Meanwhile, you can purchase the third-generation Echo Buds for $34.99 ($15 off) from Amazon, which matches
their all-time low price.

Amazon Echo Buds (third-generation, 2023) $ 35 $ 50 30 % off $ 35 $ 35 $ 50 30 % off Amazon’s newest Echo Buds lack ANC but feature a semi-open design that
should make it easier to remain aware of your surroundings. They also integrate with Alexa and support multipoint pairing. $35 at Amazon
</item 59>

<item 60>
Why the Apple Watch is being banned — and how Apple can avoid it (The Verge, 2023-12-19T18:16:57+00:00)
It’s not like how the watch uses its EKG capabilities to detect atrial fibrillation. On consumer wearables, SpO2 features generally have no medical use cases.
They’re essentially for “entertainment” purposes, and we’ve repeatedly reported that you should never, ever use them as any sort of replacement for traditional
pulse oximeters. The only real blow for Apple is if the rumors are correct and it’s working on sleep apnea detection. Losing the sensors in that instance would
make developing this feature harder. However, that feature would require a lengthy FDA clearance process. That means more advanced health features like sleep
apnea detection are more of a medium to long-term concern — and it’s very possible that Apple will have a workaround by the time such features are ready for
consumers.

That said, for this route to be successful, Iancu says it depends on the specific patent, ITC ruling, and what exactly Apple has planned as far as redesigning
the product.
</item 60>

<item 61>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
Amazon has worked with local and national governing bodies to ensure the same day delivery service complies. In a lot of ways, this is a bit of a brave new
world, and there are bound to be some stumbles on the way to a potential future where delivery drones from companies like Amazon and Alphabet’s Wing are a
common sight in the skies above our heads.

One thing Amazon has going for it on the pharmacy front is the fact that it doesn’t trade in narcotics, meaning that opioids won’t be flying over anyone’s
heads. Also, the company is going to start rolling out the new MK30 drone, which it claims is significantly quieter than the last model. Again, this is an
important thing if we’re planning to have these things buzzing around the skies.

Also worth pointing out is the arrival of the brand-new first-party system, Sequoia. The company notes:

Sequoia allows us to identify and store inventory we receive at our fulfillment centers up to 75% faster than we can today.
</item 61>

<item 62>
Beeper reversed engineered iMessage to bring blue bubble texts to Android users (TechCrunch, 2023-12-05T15:00:57+00:00)
That means that Beeper Mini can function as a true iMessage client, supporting high-resolution photos and videos, threads, replies, read receipts, direct
messages and group chats, tapback emoji reactions, editing and unsending messages, as well as support for stickers, GIFs, voice notes and more. Not yet
supported are features like live location sharing, message effects and support for FaceTime audio and video calls. Users will not need an Apple ID to use Beeper
Mini.

“It’s a full-blown iMessage app,” Migicovsky says. “For all intents and purposes, Beeper Mini looks like an iPhone [sent it].”

Apple, then, may not be able to simply block Beeper Mini texts automatically if it wanted to take action against the company, though the co-founder admits how
Apple will react is still uncertain.

However, he points to a provision in copyright law, The Digital Millennium Copyright Act (DMCA 1201 F), which says that reverse-engineering for the purposes of
interoperability is protected.
</item 62>

<item 63>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
They either refuse to look at the camera, leave, or — in Petey’s case — try to eat the camera. It’s also easier to film and interact with my cats when I have
both hands free. Case in point, I have enjoyed partaking in the cat-twirling meme — even if it was quite the feat lifting a 19-pound Pablo.

Had to get in on the cat twirling meme.

Even if you aren’t obsessed with your pets, I can see this being a more discreet alternative for a GoPro. It’d be easy to film cooking instructions, parts of
running or cycling routes, a scenic drive, or even capturing slice-of-life candids of your kids before they grow up too fast.

That said, there are quirks. What you see isn’t what the camera sees because it’s not actually in your eyeball. It’s in front of the left hinge. You have to
remember that when framing your shots, or everything will be mildly off-center.
</item 63>

<item 64>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
To my surprise, it feels less gimmicky than I expected. But despite Apple’s efforts, it doesn’t take long to run into double tap’s limitations.

Double tap makes using the Smart Stack more intuitive, but I wish it could scroll AND select. GIF by Amelia Holowaty Krales / The Verge

Media controls are a good example. Should a double tap either pause or play your music? Or should it let you skip to the next track? If you’re someone who uses
your smartwatch to control playback on smart speakers, the former makes more sense. If you’re a runner and the wrong song pops up on your playlist, the latter
is more useful. I’ve run into this in various scenarios, but this happens to be one of only two instances where you can choose what double tap does. (For me,
I’ve set double tap to skip to the next track.)

That lack of choice is also apparent in third-party apps.
</item 64>

<item 65>
A provocative role for technologists in product innovation (TechCrunch, 2023-12-21T16:35:31+00:00)
The specifics of the process and technologies are only important as they pertain to how well they solve the problem, the costs to do so, and the overall end
user experience.

Product innovation is experimental and should not always be expected to yield productive results. It requires a learning curve and patience, as the outcomes are
often ambiguous and unknown. Business leadership can struggle with this perspective because it is indefinite (in terms of results and timelines), and it is
challenging to translate pure technology innovation into value creation. A gap opens between technology and product teams wherein technology teams strain to
articulate the capabilities and value of a technology innovation, leading to unfilled promises and the perception of “technology for the sake of technology” or
quips like “a solution looking for a problem.”

The current hype cycle in AI serves as a great concrete example. For technology or product executives, the challenge is how to do more than check the AI box —
it’s about how to meaningfully incorporate AI into a product. Instead of forcing a technology onto a product, the design process flows to the technologies.
</item 65>

<item 66>
Amazon’s iRobot purchase sucks up formal competition concerns in EU (TechCrunch, 2023-11-27T23:29:10+00:00)
iRobot, which faces intense competition from other vacuum cleaner suppliers, offers practical and inventive products. We believe Amazon can offer a company like
iRobot the resources to accelerate innovation and invest in critical features while lowering prices for consumers.

Late last year the EU settled with Amazon over two earlier competition probes — one delving into antitrust concerns about Amazon’s use of merchant data to
bolster its own retail business; and a second one looking at how it operated the “Buy Box” and its Prime loyalty program.

In those cases Amazon agreed a series of commitments to end the probes — including saying it would stop using non-public data from its marketplace sellers and
boost transparency for merchants; and pledging to treat all sellers equally, regardless of whether they pay for its logistics services.
</item 66>

<item 67>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
Meta’s position that apps are somehow different, then, is a fairly extreme position to take.

“Instead of designing its products with kids’ safety and privacy in mind, Meta would rather push blame onto parents and other companies to obscure the damage
they’ve already done to young people,” said Sacha Haworth, executive director of the Tech Oversight Project, a nonprofit devoted to reigning in Big Tech, in
reaction to the news. “No one disputes that Google and Apple need to do more to protect children on their platforms, apps and devices. That fact does not
absolve Mark Zuckerberg or Meta for years of willful negligence, and this announcement shows that the company’s outright hostility toward protecting kids is
sewn into the fabric of its profit model.”

Apple and Google did not return requests for comment.

Updated, 11/15/23, 4:40 PM ET, with comment from Tech Oversight Project.
</item 67>

<item 68>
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
</item 68>

<item 69>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
The first is the company’s pilots with Agility’s Digit systems. I wrote about this a couple of times last week, including a piece titled “Humanoid robots face a
major test with Amazon’s Digit pilots” that went up over the weekend.

I do genuinely believe there are going to be a lot of eyes on this thing. It’s not that I think it’s the end of Agility if Amazon opts not to extend a contract.
It’s more that if Amazon decides to pursue it further, it’s going to cause a lot more companies to take bipedal/humanoid robots a lot more seriously. I’ve been
saying the whole time that I’m holding off on judging the efficacy of humanoids until we see more in the field, and Amazon clearly feels the same way.

The company operates at such an unfathomable scale (have you visited a regional fulfillment center lately?), that it truly needs to feel absolutely confident
before it begins implementing new technologies into its workflows.
</item 69>

<item 70>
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
</item 70>

<item 71>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
Not Sonos fast there: Audio company Sonos scored a big $32.5 million win against Google a while back. Now it transpires that the company’s patents were deemed
unenforceable and invalid. Whoops. A federal judge threw out the $32.5 million win this week.

When it clicks, it really clicks: We took a deep look at Pixel 8, and our team discovered that it delivers solid performance and design upgrades. The camera got
a particularly enthusiastic shout-out, with Darrell declaring that Google’s Pixel 8 Pro camera is the new mobile photography champ, and Brian waxing lyrical
about the phone’s picture-snapper in “The camera’s still the thing.”

Who needs computers anyway?: It seems like all our mobile devices may be starting to cannibalize sales of personal computers — Ron reports that PC shipments
decline slows in Q3 2023 and that Apple’s sales plunge over 23%.

Let’s get together

Reddit’s API-powered chaos continues, but it appears that things are starting to resolve a little.
</item 71>

<item 72>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
While you can send normal texts, most of my contacts aren’t on Messenger or WhatsApp, and these don’t natively share to non-Meta apps. I imagine this will be
more useful to you if these are apps you use frequently.

There are five mics total, including one in the nose pad that is surprisingly good at making sure you sound clear on calls.

While AI features on the glasses are in beta, I can’t say that I was ever itching to use a ChatGPT-esque bot in the ways Meta suggested (i.e., writing raps and
poems, generating excuses to get out of parties, etc.) However, down the road, audio AI bots could be a useful form of augmented reality. The first version of
the Bose Frames tried to make audio augmented reality apps a thing but crashed and burned when third-party developers didn’t glom onto the idea. Meta’s approach
is a bit different. In a future feature drop, you’ll be able to ask the AI to identify objects in your surroundings via the camera.
</item 72>

<item 73>
The Apple Watch’s double tap gesture points at a new way to use wearables (The Verge, 2023-10-25T17:04:01+00:00)
Other days, when my to-do list felt as long as a CVS receipt, I morphed into a double tap fiend, so much so that I sometimes felt like a flamenco dancer
snapping away with their castanets.

Double tap activates the primary action of an app. GIF by Amelia Holowaty Krales / The Verge

I got a rundown of how double tap works when I reviewed the Series 9 and Ultra 2, but it hits differently once you start using it in your day-to-day life.
Controlling gadgets with gestures is often gimmicky — tech that seeks to show off rather than solve a problem. But double tap does solve a genuine problem and
is born from accessible design that serves real needs. That, in turn, made me more curious about what went into creating the gesture, the tech behind it, its
limitations, and what it implies for the future of smartwatches.

The chip behind double tap

Double tap technically isn’t a new gesture so much.
</item 73>

<item 74>
Meta seeks legislation that would require parents to approve teens’ app downloads (TechCrunch, 2023-11-15T17:13:10+00:00)
“U.S. states are passing a patchwork of different laws, many of which require teens (of varying ages) to get their parent’s approval to use certain apps, and
for everyone to verify their age to access them,” she wrote. “Teens move interchangeably between many websites and apps, and social media laws that hold
different platforms to different standards in different states will mean teens are inconsistently protected,” Davis said.

Meta’s proposed “better way” of requiring parents to manage a teen’s app downloads pushes the burden back to the app stores and to parents, who often today do
not monitor or manage their teens’ smartphone use. But while it’s true that the app stores and smartphone makers would know the ages of their users, requiring
parents to approve apps is the equivalent of overriding parental discretion and choice.

Other entertainment ratings — like those for TV, movies or video games — are meant to be guidelines for parents, not laws. Meta’s position that apps are somehow
different, then, is a fairly extreme position to take.
</item 74>

<item 75>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
“But we want to continue expanding on that and making it more interactive.”

Eventually, Amazon wants to have this generative AI experience integrated at runtime for both kids and adults, but it knows it needs to proceed carefully,
especially with the former.

“We do want to integrate an LLM in runtime in a more protected way than we would integrate it for adults…However, this approach lets us iterate and figure out
the right ways to get both safe and delightful content outputted from the LLM for kids,” says Venkataswamy.

Amazon is also preparing to launch an AI-powered “Let’s Chat” Alexa experience for adults later this year, he says.

In terms of privacy, the company notes it’s not training its LLM on kids’ answers. In addition, the “Explore with Alexa” experience and any future LLM-backed
features will continue to follow the same data handling policies of “classic Alexa” (non-AI Alexa).
</item 75>

<item 76>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
As for call quality, these were good enough. I called a friend during an hour-long walk, and she was able to hear me despite beeping trucks and wind. In her
words, I sounded “echo-y,” and she could hear a lot of the ambient noise around me, but at no point was she unable to hear me. I do like that you can pair the
glasses to multiple devices and have them switch between the two — that’s something the Ray-Ban Meta Smart Glasses weren’t really capable of. However, this is
only useful if you’re getting clear glasses, as you shouldn’t be wearing sunglasses indoors while on your laptop.

The right side has two action buttons. The volume rocker is on the left side. You can also see some of the directional speakers and mics.

The controls are at least easy to navigate. On the left arm, you’ve got a self-explanatory volume rocker. (Though, I found myself reaching for the volume rocker
on my phone far more often.
</item 76>

<item 77>
The best Black Friday headphone deals from Sony, Apple, Bose, Beats and more (Engadget, 2023-11-24T14:30:56+00:00)
There’s no auto-pausing when you remove the headphones, either, and the design is mostly made of plastic. But if you like the Beats style, those flaws should be
a little easier to accept at this price.

Amazon Echo Buds (2023)

We recommend the Amazon Echo Buds in our budget wireless earbuds guide to those who hate the feeling of traditional in-ear headphones. They’re now down to $35
for Black Friday, a $15 drop that matches an all-time low. The Echo Buds have a semi-open design, so they let in a good amount of outside noise and can’t
produce deep bass, but some will find the shape preferable to a pair that sticks in their ear canals. They can sound perfectly decent with a bit of EQ tweaking,
while features like multi-device pairing, wear detection and hands-free Alexa are all nice to have.
</item 77>

<item 78>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
There’s a library of gestures in the app, but the most basic ones are tapping once to pause / play audio and sliding forward and back to control volume. Tapping
twice will play the next track, while three taps will let you go back a track. If you enable Spotify Tap, you can tap and hold to play your automatic
recommendations based on your favorites. On the left arm, right on the hinge, there’s also a small toggle that lets you cut the Bluetooth connection and power
to the camera.

Audio quality for music and podcasts is on par with other smart glasses. Like other open-ear headphones, they’re not the best at reproducing thumping bass, but
they are better than any ambient mode at helping you maintain situational awareness. Noise-canceling headphones, however, are much more effective at blocking
out the world.

The arms are thick because they contain a lot of the smarts, like mics and directional speakers, that make these a solid pair of open-ear headphones.
</item 78>

<item 79>
If your startup doesn’t seem impossible at first, it’s not hard enough (TechCrunch, 2023-11-03T19:05:30+00:00)
The focus of the M3 chips is enhanced graphical capabilities. Compared to the previous M1 chip, Apple asserts that the M3 renders at 2.5 times the speed and has
a CPU that is 30% faster. The event’s videos looked great (of course they did — they were produced by Apple), but one delightful quirk was that they were all
shot on iPhones, showing off that the phones are becoming more and more capable, even for professional work.

Magic Leap, an augmented reality hardware company, has replaced its CEO Peggy Johnson with Ross Rosenberg, marking the completion of its enterprise pivot.
Johnson joined Magic Leap in August 2020 and led the shift in business strategy. Her successor previously served as executive at Belden and First Solar, and
will now guide the company through its next period, as the company faces the daunting challenge of achieving profitability.

More from hardware land:

Is it a bird? Is it a plane?: Shield AI, a startup specializing in autonomous flying systems for the U.S.
</item 79>

<item 80>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Amazon has a bunch of private-label clearance on sale for up to 55 percent off. Want D-cell batteries for $5? Here you go. How about compostable plates for $8?
Giant crayons for $9? A truly hideous fanny pack for $12? The point is, there are 10 pages full of random items to choose from, and all of them are cheap. Go
wild.

Photograph: Amazon

Other Echo Show devices are also on sale, but the Echo Show 8 is our favorite. This product comes with a free trial of Alexa Together, an Amazon service that
aims to replicate the tasks of a caregiver. It usually costs $20 per month. Set a reminder to cancel it if you aren't interested in subsequent charges.

The Echo Studio is the best-sounding Alexa speaker, but it's also pretty expensive. This price matches a low we've seen just once before. It has more powerful
sound in general, but the changes are especially noticeable on the low end.
</item 80>

<item 81>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
I’ll talk about machine learning and then generative AI. I think that Amazon has been at the forefront of machine learning for decades now. As you can imagine,
early on with Jeff [Bezos], if you needed to predict where inventory needed to go, one person couldn’t do that. We’ve involved machine learning as part of that,
from the get-go. AWS has the Machine Learning Toolkit. Now that involves generative AI, and there’s over 100,000 businesses that are using that toolset today.
We’re seeing where it’s going. We have what we call Codewhisperer that will help us in our actual coding of the robotic systems.

Real language?

Exactly right. If you’re trying to do this procedure or routine, it suggests you can write your subroutine this way. Cut and paste it. Very straightforward,
very easy. It helps with the overall productivity. In robotics, generative AI has a lot of promise.
</item 81>

<item 82>
200+ of the best deals from Amazon's Cyber Monday sale (Mashable, 2023-11-27T08:45:59+00:00)
27, includes both a ton of deals carried over from Black Friday plus some new ones.

We're curating a running list of Amazon's best Cyber Weekend deals, spotlighting some of our favorites and noting when good deals inevitably sell out. Read on
for the full rundown, and check back often: We're going to be updating this story incessantly as the sale continues, as well as our even bigger (if you can
imagine) list of Cyber Monday deals across more retailers.

Note: All newly added deals are marked with a ✨, while deals with a 🔥 have dropped to an all-time low price. Amazon's invite-only deals for Prime members are
marked with a 📨. Deals with a strikeout were either sold out or expired at the time of writing.

Echo, Fire TV, and Kindle deals

Why we like it

An Echo Show is a subtle yet game-changing addition to any room — and for less than $40 with this rollover Black Friday to Cyber Monday deal, there's little
reason to not make your life easier.
</item 82>

<item 83>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
That’s a cool idea, and I’ll be eager to see how it works if and when it arrives.

But all said and done, I’m glad Meta didn’t bother attempting a smart display. The tech isn't there yet. When I tried Google Glass Enterprise Edition, Epson
Moverio glasses, and Focals by North, trying to focus on the information overlays was hard on my eyes. That’s because these tend to rely on projection tech,
which can get easily washed out by bright ambient light. And navigating screens usually requires some kind of physical control. It’s clunky, kills battery life,
and introduces the problem of developing third-party app ecosystems.

Privacy: am I the glasshole?

It’s hard to think of smart glasses without remembering that time when a pair of Google Glass got ripped off a person’s face. How subsequently, the people
wearing Glass were dubbed glassholes, and how some public spaces banned the device entirely.

But we live in a different era now.
</item 83>

<item 84>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
So far, its plan to forgo the gigafactory for local microfactories has proved anything but, writes Harri — thanks to missed production targets, low cash
reserves, layoffs and a pivot.

Audio

It’s winter, it ain’t getting warmer (at least here in NYC), and I’d argue that there’s no better place to be than snuggled up indoors with a podcast for
company. If you’re in need of material, TechCrunch has a few that should definitely be on your radar.

This week on Equity, the crew dove deep into the encouraging signs from the fintech startup market, starting with Klarna’s Q3 results. From there, they looked
at buy now, pay later consumer behavior and fintech fundraising results with a 2021 flavor.

Meanwhile, Found featured Nasrat Khalid of Aseel, which started as an e-commerce company making it possible for local artisans in Afghanistan to sell to
customers across the world.
</item 84>

<item 85>
Beeper reversed engineered iMessage to bring blue bubble texts to Android users (TechCrunch, 2023-12-05T15:00:57+00:00)
That won’t necessarily prevent Apple from sending Beeper legal a Cease and Desist, of course. Apple previously sued spyware maker NSO Group to block it from
using Apple’s services, and it could likely make a legal case here, as well, if it chose to. What may hold it at bay is the Digital Markets App (DMA), a law in
Europe that says big tech companies will have to have an interoperable interface for their chat networks. There are also stirrings of antitrust efforts in the
U.S., where Apple is under federal scrutiny, which could make for bad timing to target Beeper, too.

But to be fully trusted, Beeper Mini will need to be audited by a third party — something it has not yet done. In addition, Beeper uses certificate pinning,
which makes network traffic analysis more difficult to perform in order to verify its claims. The company says its external audit is still “in progress” but it
has performed an internal audit.
</item 85>

<item 86>
Amazon’s iRobot purchase sucks up formal competition concerns in EU (TechCrunch, 2023-11-27T23:29:10+00:00)
Today’s announcement by the EU, following several months of in-depth examination looking at how the transaction might impact competition, lays out formal
concerns for Amazon to respond to. The EU’s objections focus on foreclosure risks.

The EU says its concerns focus on whether the deal will give Amazon the ability and incentive to foreclose iRobot’s rivals by deploying strategies aimed at
preventing competitors from selling RVCs on Amazon’s marketplace and/or making it harder for them to do so — such as by delisting rival products; reducing their
visibility in both non-paid (i.e. organic) and paid results (i.e. ads) displayed on its marketplace; limiting their access to certain widgets it operates (such
as the “other products you may like” feature) or “certain commercially-attractive product labels” (e.g. ‘Amazon’s choice’ or ‘Works With Alexa’); and/or by
directly or indirectly raising the costs of iRobot’s rivals to advertise and sell their RVCs on its marketplace.
</item 86>

<item 87>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
Those get you the option of transition lenses, too, though the third-gen Echo Frames are at least on a similar playing field when it comes to style. Likewise,
the Bose Frames Tempo and Soprano have a retail price of $249 — and can be found on sale for around $200. Those have similar battery life and better sound
quality.

Audio definitely leaks on these in quieter spaces.

These make some small moves in the right direction. Again, improving the range of available styles was a much-needed change. It’s good to beef up the audio, but
it wasn’t enough of a change to make these stand above the competition or a compelling alternative to wireless earbuds. But perhaps most crucially, I wasn’t
convinced to use Alexa more than I otherwise would have. As it stands, I think Amazon’s getting there with form. It’s just not quite there with function.
</item 87>

<item 88>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
The latter is more of a boxy, Wayfarer-esque frame and gives you the option of sunglass or blue light filtering lenses.

I have a low nose bridge, so I had to keep pushing these up after a few seconds.

Because the Cruiser only comes with sunglass lenses, I wore these during my commute and on outdoor walks. They are a vibe. I’ve been described as channeling
Yeezy, a Kardashian reject, a card-carrying member of the Jersey Shore mafia, and a time traveler from the ’80s. I most definitely have turned heads while on
the street. I had fun wearing these, and most folks could pull this off so long as they put a little swagger in their step — but personally, this isn’t the
style I’d pick for my day-to-day sunnies, mostly because they didn’t fit my face well. While these are made of a lightweight acetate weighing 46.3g, I have a
low nose bridge, and these were slipping down my face every five seconds.
</item 88>

<item 89>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
“What our AI is doing is taking trusted content and then figuring out what’s fun, looking at what’s fun, turning them into a trivia question — so it is doing
useful things for us at scale that we wouldn’t have been able to do without this tooling…but we feel really good about the safety guardrails that are in place
right now in terms of content,” says Venkataswamy.

To access the new experience, kids can trigger the AI-generated facts or trivia in one of two ways. They can either utter a particular phrase that kicks off
“Explore with Alexa,” like “Alexa, let’s explore animals” or “Alexa, tell me an animal fact.” But the more interesting way to use this feature is to have kids
engage in organic conversations with Alexa where this topic could come up. For instance, a kid might ask “What does a lion’s roar sound like?” or “How fast can
a cheetah run?” This would also allow kids to enter the more conversational Q&A experience.
</item 89>

<item 90>
Google fakes an AI demo, Grand Theft Auto VI goes viral and Spotify cuts jobs (TechCrunch, 2023-12-09T21:16:17+00:00)
Before Rogier launched MasterClass, he worked as a VC, and — through his connections — he received a $500,000 seed round before he even had an idea for a
company.

And on Chain Reaction, Jacquelyn interviewed David Pakman, managing partner and head of venture investments at CoinFund. Before CoinFund, David spent 14 years
at the venture capital firm Venrock. He also led the Series A and B rounds at Dollar Shave Club, which was acquired by Unilever for $1 billion. And, in 1991,
David co-created Apple Music when he was part of Apple’s system software product marketing group.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
</item 90>

<item 91>
Amazon brings conversational AI to kids with launch of ‘Explore with Alexa’ (TechCrunch, 2023-10-25T13:00:49+00:00)
“The way that we’ve integrated an LLM here is we use it to generate content at scale offline, and then go through a review process that includes both humans, as
well as AI, and then take that reviewed content and then put it into our experience,” he says.

In other words, kids aren’t using generative AI on the fly when conversing with Alexa, and the content is pre-reviewed and comes from a small dataset of just
animal facts and sources.

However, because the AI can generate tens of thousands of potential responses, not every answer can be reviewed by a human before being added to the experience.
To that end, Amazon is also using AI to help it review the materials it’s using for “Explore with Alexa.”
</item 91>

<item 92>
Founders, are events useful? (TechCrunch, 2023-10-13T19:05:37+00:00)
(Spoiler alert: Yes.)

Rumors are swilling that OpenAI may be considering developing its own AI chips. That’s going to get interesting, especially if you’ll recall that Nvidia’s
ongoing stock market rally is likely driven by the current boom in AI. The company’s ChatGPT’s mobile app hit a record $4.6 million in revenue last month, but
growth is slowing. Oh, and there’s no need to shed tears for Nvidia quite yet; Brian’s piece breaking down how Nvidia became a major player in robotics is super
interesting.

Adobe has doubled down on its Firefly generative AI models. This week, Frederic covered how the software can now generate more realistic images and can help
artists create vector graphics in Illustrator. Neato.

More on the AI front

If AI can’t go to the mountain, the mountain will come to AI: Dutch startup Tidalflow exits stealth with backing from Google’s Gradient Ventures. It is aiming
to help any software play nice with ChatGPT and other LLM ecosystems.
</item 92>

<item 93>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
A version of this post first appeared in TechCrunch’s weekly robotics newsletter, Actuator. Subscribe here.

Last week was a busy one for robotics. We had RoboBusiness in the Bay, ROSCon in New Orleans and Amazon’s Delivering the Future event in Seattle. I ended up
choosing the latter, as I’d gotten quite a bit out of the 2022 version of the event, held at a fulfillment center outside of Boston.

This year’s event was two days. The first was held inside the Spheres, the big, glass pair of geodesic domes outside the company’s South Lake Union
headquarters. The spaces are actually multifloor functional greenhouses, so it’s a bit of a temperature adjustment coming in from Seattle October weather. That
said, it’s pretty great being inside a muggy glass structure in the rain — an opportunity one gets only 150 or so days a year.

Amazon made a number of announcements on the robotics front this year.
</item 93>

<item 94>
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
</item 94>

<item 95>
The new, ‘efficient’ Spotify has a very different approach to podcasting (The Verge, 2023-10-25T16:10:29+00:00)
CEO Daniel Ek echoed that sentiment. “We’re constantly finding new ways to bring more efficiencies out of the business… We’ve seen some improvements, but you
should expect us to continue to look for more improvements going forward because that’s just our modus operandi.”

While Ek and Vogel really hammered that “efficiency” theme (according to my transcript, they said the word more than 30 times over the course of the 50-minute
call), what was left unsaid about podcasting spoke louder. In the past, they would excitedly tout how many millions of podcasts were on the platform, the latest
new celebrity show, and the area’s explosive growth. But as investors have run out of patience for the time and money such ambitions required, the company’s
leadership changed its tune.

Rather than emphasizing, say, its new revenue sharing deal with Trevor Noah or the reliability of The Ringer, Ek pointed to Spotify’s new AI-driven translation
product.
</item 95>

<item 96>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Engadget has been testing and reviewing consumer tech since 2004. Our stories may include affiliate links; if you buy something through a link, we may earn a
commission. Read more about how we evaluate products.

Amazon's October Prime Day sale officially ended on Wednesday, but a few of the deals are still live as we head into the weekend. If you were hoping to check
off a few more names from your holiday gift list or buy something for yourself at a discount, see what remains on sale below. We combed through our coverage
over the past few days to find the best of what's left. While Amazon has returned most of their own devices, like Echos and Kindles, back to their full prices,
a handful of products from other brands like Google, Samsung and Anker, have maintained the lows they hit on Prime Day. Here are the best deals from Prime Big
Deal Days that you can still get right now.
</item 96>

<item 97>
The Ray-Ban Meta smart glasses actually make the future look cool (The Verge, 2023-10-20T14:00:00+00:00)
I’m glad that was a conversation I had beforehand, but would anyone in 2023 feel compelled to do this with phones? I can’t count the times I’ve seen people take
photos of weddings and post them directly to their own personal feeds.

Am I the glasshole for filming my commute to test these glasses?

This applies to so many scenarios. If I take concert footage, am I the glasshole? What if I’m house hunting and want to remember what a property looked like
later? Do I alert the real estate agent? What if I’m wearing these as headphones, enter a public restroom, and somebody freaks out because they notice I’m
wearing smart glasses? Am I the glasshole for filming my commute to test these glasses? Or is asking permission from my fellow commuters potentially opening me
up to physical harm? Is wearing what’s essentially a face-mounted bodycam an invasion of privacy, or is it a safety tool?
</item 97>

<item 98>
Amazon’s latest Echo Frames are more style than substance (The Verge, 2023-12-07T15:00:00+00:00)
On a loud train, I couldn’t even hear it despite turning the volume up to the max.

This isn’t a problem limited to the Echo Frames — it’s a common problem with any open-ear audio headphones. That said, the same song on the Meta smart glasses
sounded a bit richer. These were a lot better for podcasts or less bass-heavy songs, but you still can’t get away from the feeling like you’re listening to
something from a few feet away instead of right next to your ear.

I don’t love the charging stand, but battery life has been improved.

At the same time, there’s a fair amount of audio leakage. No one asked me to turn things down while I was commuting. Trains and city noises are loud. But at the
same volume in the office, all of my co-workers could hear that I was listening to something. They might not have been able to discern the song, but it was loud
enough to be distracting.

As for call quality, these were good enough.
</item 98>

<item 99>
Beeper Mini is back in operation after Apple’s attempt to shut it down (TechCrunch, 2023-12-11T18:08:48+00:00)
In tests, signing in with our Apple ID generated an Apple prompt that noted our ID was being used to sign in with a device “near Los Angeles, CA” (where we are
not located.) We received an error message “2FA submission error” after updating the app, but an uninstall/reinstall fixed this. We understand this is a known
bug.

After setting up the new Beeper Mini, a message appeared on our iPhone that said: “Device Added to Your Account. A Mac now has access to iMessage,” which offers
a hint as to Beeper’s fix.

Apple has not yet gotten in touch directly with Beeper, having only released a statement to the press. It’s unclear at this time if, how, or when it will be
able to disable Beeper’s updated build.
</item 99>

<item 100>
Amazon’s iRobot purchase sucks up formal competition concerns in EU (TechCrunch, 2023-11-27T23:29:10+00:00)
At the time the EU’s then competition chief, Margrethe Vestager, trumpeted the outcome as setting what she dubbed “new rules for how Amazon operates its
business in Europe” — arguing the settlement meant the ecommerce giant could “no longer abuse its dual role” as marketplace operator and own brand retailer; and
further claiming the outcome would ensure “competing independent retailers and carriers as well as consumers will benefit from these changes opening up new
opportunities and choice.”

Given the commitments the EU already extracted from Amazon after those earlier investigations it’s interesting to see the bloc remains concerned over levers the
ecommerce behemoth still has its disposal to potentially influence competitive outcomes on its marketplace vis-à-vis iRobot vs rival robot vacs.

Since then Amazon has also been named a gatekeeper under the EU’s shiny new ex ante competition regulation, the Digital Markets Act — which lists its
marketplace as a core platform service. This designation means Amazon must comply with a series of up-front obligations, which include restrictions on self
preferencing.
</item 100>
=== END ITEM id=a8b721c051a103e9 ===
