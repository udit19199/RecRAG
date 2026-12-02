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

=== ITEM id=45c768129437f583 ===
Gold sentences and facts:
Sentence 0: It is also the only thermostat that works with the new smart home standard, Matter, so it's compatible with every major smart home platform, including Apple Home.
  Fact 0.0: This thermostat is the only thermostat that works with the new smart home standard, Matter.
  Fact 0.1: This thermostat is compatible with every major smart home platform, including Apple Home.
Sentence 1: It’s also compatible with the first-gen Apple Pencil and the Smart Keyboard and is the only iPad that still has a 3.5mm headphone jack.
  Fact 1.0: This iPad is also compatible with the first-gen Apple Pencil.
  Fact 1.1: This iPad is also compatible with the Smart Keyboard.
  Fact 1.2: This iPad is the only iPad that still has a 3.5mm headphone jack.

Retrieved items:
<item 1>
What to know about Fortnite maker Epic Games’ antitrust battle with Google, starting today (TechCrunch, 2023-11-06T16:47:11+00:00)
This program, still in pilot testing, is open to all developers who sell apps in the 35 markets where it’s now available, including the U.S., and reduces the
standard commission by 4% for companies who choose to use their own payment processing solution. Spotify and Bumble were the initial testers for the new system,
first introduced in November 2022, and Match, as part of its settlement agreement, will also now take advantage of this option.

Google will also argue that its commissions aren’t just tied to payment processing, but rather help it to develop other features and controls to keep Android
users safe and guide them to discovering new applications, as well as help fund the tools and services developers need to build and grow their apps. Google also
helps developers reach a broader audience beyond the mobile phone, with support for Android across platforms, ranging from tablets to TVs to autos and more. And
it will note that 99% of its developers qualify for a commission of 15% or less, based on their revenues.
</item 1>

<item 2>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Nevertheless, if you’re comfortable with these omissions, the first-gen model is still a good wearable to buy at this price.

Google Pixel Watch $ 200 $ 350 43 % off $ 200 $ 200 $ 350 43 % off Google’s first in-house smartwatch has a beautiful domed display and native Fitbit
integration for health tracking. The 41mm wearable comes with six months of Fitbit Premium and three months of YouTube Music. Verge readers can buy the wearable
at Wellbots for $199.99 when they use coupon code VERGEPIX80 at checkout. $200 at Wellbots

In case you missed it, you can still buy a couple of Blink security cameras and video doorbells for about half the price, which translates to some pretty good
deals on Blink Mini cameras and other gadgets.
</item 2>

<item 3>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Ray reassured me that I was not crazy. Google results today do feel different from how they felt just five or six years ago for two major reasons. The first was
Google’s response to the disinformation panic around the 2016 election, which involved questioning the notion that the most reliable information could be chosen
by a form of popularity, meaning how many links a site received from other sites. As a result, the algorithm seemed to change its approach to links, especially
when it came to news and sites offering legal, financial, or health advice, and instead paid more attention to what Google came to call E-E-A-T: experience,
expertise, authoritativeness, and trustworthiness.

“E-E-A-T has had a pretty big impact on what types of results you see,” Ray told me. She’s done extensive (and fascinating) research around how certain sites
have fared under these new guidelines: Urban Dictionary, down! Mayo Clinic, up! Some people consider EEAT part of what’s making results better than ever.
</item 3>

<item 4>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Acknowledgments

The authors thank all participants of the US CLIVAR pattern effect workshop. M.Z.’s work was supported by the U.S. Department of Energy (DOE) Regional and
Global Model Analysis program area and was performed under the auspices of DOE by Lawrence Livermore National Laboratory under contract DE-AC52-07NA27344. P.C.
was supported by the UK Natural Environment Research Council, grants NE/T006250/1 and NE/V012045/1. T.A. was supported by the Met Office Hadley Centre Climate
Programme funded by the Department of Business, Energy and Industrial Strategy and received funding from the European Union’s Horizon 2020 research and
innovation program under grant agreement 820829. M.R. was supported by NASA under grant 80NSSC21K1042.

References

Andrews, T., et al. (2022), On the effect of historical SST patterns on radiative feedback, J. Geophys. Res.
</item 4>

<item 5>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Ultimately, whether it's worth getting a Nest Hub or Echo Show depends on what services you use: If you own a bunch of Nest devices and depend on apps like
Gmail, Google Calendar and Google Photos, Google's display will make sense. If you want a larger model with a webcam and stronger speakers, the 10-inch Nest Hub
Max is also on sale for $129.

Samsung T9 SSD

The latest Samsung T9 portable SSD is on sale for $110 right now for a 1TB drive, which is the best price it’s been since it came out last month. You can snag
this Black Friday deal from Amazon or Samsung directly. The T9 is the newest iteration of Samsung’s popular portable drive that we’ve long been fans of, and it
supports read and write speeds of up to 2,000 MB/s. It also has dynamic thermal guard to prevent overheating, plus it comes with a USB-C to C and USB-C to A
cords so you can use it with a variety of devices.
</item 5>

<item 6>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
You can read our reviews of the Arc, Beam, Ray, Roam and Era 100 for more details on what to expect from those devices. Generally speaking, we like Sonos
speakers for delivering relatively clean and balanced sound and a straightforward app that lets you connect to numerous music services. Their main appeal,
however, is their ability to link up with the company's other devices in one connected audio system. Deals on any Sonos gear are fairly uncommon, so this is a
good chance to save if you're looking to build out your own system. Sonos says this sale will run through November 27.

Google Nest Thermostat

Google’s Nest Thermostat is on sale for $90 right now, which is $40 off and close to a record low. It’s a pared-down version of the Nest Learning Thermostat,
but it has plenty of smart features and should help you save on energy costs over time.
</item 6>

<item 7>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
Anyone spotting a trend here?

Nikola, the electric and hydrogen-powered heavy truck maker, was awarded $165 million from its founder and former executive chairman, Trevor Milton, in an
arbitration proceeding.

Nio has opened its 2,000th Power Swap Station in China, nearing its goal to build 2,300 stations by the end of 2023. The company has expanded on its strategy of
swapping out EV batteries, rather than charging them, an infrastructure-intensive process that has the potential to make topping up a battery as quick as
filling up a gas tank.

Tesla has the attention of the U.S. Department of Justice — again. This time it has received requests for information, including subpoenas from the DOJ related
to perks, the advertised range of its EVs and personnel decisions.

In-car and mobile tech

Google Maps and Waze stopped live traffic updates in Israel and the Gaza Strip at the request of the Israel Defense Forces.
</item 7>

<item 8>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
$130 at Amazon

Smart speakers and displays

Echo smart speaker (fourth-gen) $ 55 $ 100 45 % off $ 55 $ 55 $ 100 45 % off The best Amazon Alexa smart speaker, thanks to its excellent sound, nice design,
and built-in smart home hub, the Echo (fourth-gen) is a great way to get started with the smart home. Along with being a smart speaker it’s also a Matter
controller, Thread border router, and Zigbee bridge, so it can connect all your gadgets to your smart home. $55 at Amazon

Smart lighting, locks, and more

TP-Link Tapo L930-5 smart light strip $ 35 $ 50 30 % off $ 35 $ 35 $ 50 30 % off A great price for a great smart light strip that works with every smart home
platform including Apple Home.
</item 8>

<item 9>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
This site is protected by reCAPTCHA and the Google Privacy Policy and Terms of Service apply.
</item 9>

<item 10>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Although GameStop only mentioned Amazon in the tweet, others have reported that the store will price-match items purchased from Target and elsewhere.

Google will match online pricing from select retailers — specifically Amazon, Best Buy, Walmart, B&H Photo, and Target — if a request is made within the
standard return period. It doesn’t, however, match preorder pricing from other retailers or carrier deals. The product also must be identical, right down to the
color and configuration, and must be in stock. Plus, you need to provide a public link to the promo page or product listing to verify the rival’s price.

You may also get the difference if a product purchased from the Google Store lowers in price within the standard return period. To get the price match or
correction, contact Google.

The Home Depot will match the price of identical, in-stock products from other retailers, except for membership-based wholesalers.
</item 10>

<item 11>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
$400 at Amazon

For a basic bump-and-roll Roomba, you can’t go wrong with the Roomba 692 , down from $299.99 to $165.

, down from $299.99 to $165. For a true budget bot, the Shark Ion AV753 robot vacuum is just $129.99 ($100 off). This is one of my favorite budget bots. Read my
review.

Security cameras and doorbells

Google Nest Cam (indoor, wired) $ 70 $ 100 30 % off $ 70 $ 70 $ 100 30 % off The most stylish, if least flexible, indoor camera, Google’s Nest Cam (indoor,
wired), is on sale for $69.99. With the option of 24/7 recording, plus smart alerts for people, pets, and more, this is a reliable camera for keeping an eye on
your home. Read our review.
</item 11>

<item 12>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
That’s not bad considering Google’s first-gen smartwatch retailed for $349.99 when it first launched a little over a year ago.

The first-gen Pixel Watch may not be as capable as the new Google Pixel Watch 2, but they have a number of strengths in common. Both offer health and
fitness-tracking features powered by Fitbit, allowing you to enjoy special features like FDA-cleared EKGs. The wearables also support Google services like
Google Assistant and Google Wallet. And now, thanks to the new Wear OS 4 update, you get access to the Google Calendar app, Gmail, and the new Safety Check
feature introduced with the new wearable.

There are some trade-offs, though. The Pixel Watch 2 offers superior battery life, whereas the last-gen model struggles to last a full day. The newer wearable
also sports some new tricks, including Sleep Profiles, abnormal heart rate tracking, and nightly SpO2 features.
</item 12>

<item 13>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
It is a dual-band (2.4-GHz and 5-GHz) system with parental controls and basic security, and performs dependably well. It is frequently discounted, and usually
hovers between $160 and $180, but we have only seen it this low before for Lightning deals.

If you want an elegant mesh system to bring Wi-Fi to every nook and cranny of your home, the Google Nest Wi-Fi Pro (7/10, WIRED Recommends) is one of our
favorite mesh systems. Easy to set and forget, it employs the 6-GHz band for backhaul. Each unit covers 2,200 square feet and can connect up to 100 devices.
Sadly, they are not backward compatible with older Nest routers.

Jump to a Topic: PC and Gaming Deals, Home and Kitchen Deals, TV Deals, Watch and Fitness Tracker Deals, Headphone and Earbud Deals, Smart Home Deals, Speaker
Deals

Speaker Deals

Want better sound?
</item 13>

<item 14>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
This model is Energy Star-certified and will automatically turn temperatures down in your home when you leave the house, and you can adjust heating and cooling
schedules from your phone.

Google Pixel 8 Pro

Google’s latest flagship smartphones are up to $200 off for Black Friday, including the Pixel 8 Pro, which you can snag for $799. The standard Pixel 8 is as low
as $549 depending on the storage capacity you choose as well. These are the best Android phones available right now thanks to some substantial upgrades Google
brought to each handset this time around. They both have upgraded Tensor G3 processors, vivid OLED displays with 120Hz refresh rates, excellent cameras and
solid battery lives.

Google Pixel Buds Pro

The Google Pixel Buds Pro are on sale for $115 at Wellbots. That’s the best price we’ve ever seen on what we consider to be the best wireless earbuds for
Android users.
</item 14>

<item 15>
OpenAI hosts a dev day, TechCrunch reviews the M3 iMac and MacBook Pro, and Bumble gets a new CEO (TechCrunch, 2023-11-11T21:15:53+00:00)
It has evolved into working in humanitarian aid, delivering emergency food supplies to people in need in Afghanistan and Turkey.

TechCrunch+

TC+ subscribers get access to in-depth commentary, analysis and surveys — which you know if you’re already a subscriber. If you’re not, consider signing up.
Here are a few highlights from this week:

Another superconductor disappointment: Tim writes that a new, supposedly room-temperature superconducting material isn’t what the scientific community hoped it
would be. With the Nature-published paper detailing the material facing retraction, the odds of researchers discovering a room-temperature superconductor are
looking even longer.

Klarna inches toward an IPO: Mary Ann and Alex write that Swedish fintech Klarna is taking steps toward an eventual IPO. The company has initiated a process for
a legal entity restructuring to set up a holding company in the U.K.
</item 15>

<item 16>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
We gave that one a score of 83 back in 2021, though our review found the Echo Show 8 to be a better value for most.

Google Nest Hub

If you're partial to the Google Assistant, Google's Nest Hub is also on sale for $50 at Target and Walmart. That's $10 higher than its all-time low but still
$50 off Google's list price. The Nest Hub is the top overall pick in our smart display buying guide, and we gave it a review score of 89 back in 2021. It has a
7-inch screen, so it's a bit bigger than the Echo Show 5 but should still be compact enough to fit neatly in a bedroom or small office. While it lacks a
built-in camera, that may be a selling point for those who especially sensitive to their privacy (though no smart display is truly privacy-conscious).
</item 16>

<item 17>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
And if you have, our thanks. Now, let’s get on with the news.

Most read

Altman backs teen entrepreneurs: Sam Altman is among the backers of an AI startup, founded by two teenagers, that’s aiming to assist businesses in automating
workflows in “previously unexplored” ways. Manish writes that Induced AI, founded this year, lets businesses input their back-office tasks in plain English and
converts the instructions to pseudo-code in real time.

Google unveils new hardware: This week was Google’s annual hardware event, where the search and consumer tech giant showed off what it’s been working on.
Christine wrote up a thorough roundup of the news, which included updates on the Pixel 8 and Pixel 8 Pro, Pixel Fold, Android 14, Pixel Buds, Google Assistant,
Bard, Pixel Watch 2 and other goodies.
</item 17>

<item 18>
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
</item 18>

<item 19>
These Are Our Favorite Walmart Cyber Monday Deals (Wired, 2023-11-27T14:22:26+00:00)
It offers up to 3K resolution, a second telephoto lens to zoom in, 360-degree pan, and 70-degree tilt, and comes with a solar panel and 8 GB of onboard storage.
The limited frame rate and flaky AI detract slightly, but it's a decent option for the backyard. We stopped recommending Eufy cameras after a couple of security
incidents but started testing again recently after the company took steps to improve.

The smartest indoor security camera you can get, Google's Nest Cam (Wired) blends in easily and accurately detects people, animals, and vehicles. It boasts HDR
and a high frame rate to make the most of the 1080p footage. Sadly, you only get three hours of history unless you subscribe to Nest Aware starting from a
pricey $6 per month, though it does also include familiar face recognition.

A solid Wi-Fi 6 mesh system from TP-Link, the Deco X20 appears in our Best Mesh Routers guide as the budget pick.
</item 19>

<item 20>
5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31T02:30:32+00:00)
Bellshaw pulled up a message exchange in 2021 where Pichai asked for history to be turned off in a group chat. Pichai responded that he wanted to discuss a
personnel matter and the subject had nothing to do with the litigation hold, which he said he takes great care to comply with.

A moment of nostalgia for Internet Explorer

Cast your memories back to 2005, when Microsoft’s Internet Explorer became the default search engine. Back then, Google’s legal chief David Drummond sent
Microsoft an angry letter, saying that making Internet Explorer the search default was anticompetitive. Oh, how the tables have turned.

After establishing that Google understands the inherent value of defaults, Bellshaw brought up Drummond’s letter to establish the hypocrisy of Google today. The
letter declared that problems with a default setting are made worse by how changes to defaults are handled, and that most end users “do not change defaults.”
</item 20>

<item 21>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
They deliver even more value to Pixel phone owners as well, who can enjoy exclusive access features like head tracking spatial audio and Google’s Clear Calling,
which reduces background noise during calls.

Google’s Pixel Buds Pro $ 117 $ 200 42 % off $ 117 $ 117 $ 200 42 % off Google’s Pixel Buds Pro are the company’s first earbuds to include active noise
cancellation. They combine impressive sound, great battery life, and good comfort — all without the connection issues of earlier models. And right now, Verge
readers can pick them up at Wellbots for $116.99 ($83 off) with offer code VERGE83. $117 at Wellbots

Speaking of Google gadgets, right now Verge readers can save an extra $80 on the already discounted Google Pixel Watch when they use promo code VERGEPIX80 at
Wellbots, which drops the checkout price to $199.99.
</item 21>

<item 22>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Right now it's on sale for $60, but an on-page 15 percent coupon brings it back to that Prime Day low. This device has a strap on its back that works well on
belts, backpacks, or even bike handlebars, so it’s easy to take on the road. And "on the go" is where the StormBox Micro 2 performs best, as it’s more about
portable volume than pure fidelity.

Google Nest Wi-Fi Pro 6E

The Google Nest Wi-Fi Pro 6E is holding strong at $300 right now for a pack of three routers. That's within a dollar of the lowest price it's sold for on
Amazon. It's one of the best Wi-Fi 6 router systems you can get at the moment thanks to its easy setup process, convenient Google Assistant integrations and
Matter and Thread support. If you're looking for a not-too expensive way to upgrade your home Wi-Fi system, and one that will take little time to set up,
Google's is the one to get.
</item 22>

<item 23>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The question remains, why do users prefer Google? And if the answer, as Walker says, is that Google is simply better, the question becomes whether that’s down
to its scale, its longevity, its ubiquity and all the user data it sucks up, which no other company could possibly match.

For the US, which has to prove that Google somehow broke the law to achieve the status quo, this legal case could be an uphill battle. But for the rest of us,
it offers a rare opportunity for some insight into what the tech giant does with its enormous market share. Is it still focused on being the best? Or, as has
been alleged, does it use its ubiquity to squeeze us for money even at the expense of product quality? How ‘organic’ are Google’s results? This month, Wired
posted an opinion article by lawyer and privacy advocate Megan Gray, which alleged that Google had accidentally revealed during the trial that it manipulates
people’s search queries for maximum ad revenue.
</item 23>

<item 24>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
For six months of stored footage, you'll need a Nest Aware membership.

Google Nest Thermostat

Google Google Nest Thermostat $90 $130 Save $40 The Google Nest Thermostat lets you control your heating and cooling from anywhere and suggests tweaks to help
you save money. This Black Friday deal takes $40 off the list price. $90 at Amazon

In other Google deals, the Nest Thermostat is on sale for just $90, which is only about $10 more than the lowest price we've tracked and $40 off Google's MSRP.
This is Google's entry-level smart thermostat, but it still lets you control your heating and cooling from anywhere, suggests tweaks to help you save money, and
in some cases, can entitle you to rebates from your utility provider. It's all relatively easy to program, and it works with Google's Nest Hub and other smart
displays like the Echo Show.

Beats Studio Pro

The Beats Studio Pro headphones are on sale for $180 right now.
</item 24>

<item 25>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
It can work with Liftmaster and Chamberlain doors with a simple add-on accessory.

MyQ Chamberlain Smart Garage Control $ 22 $ 30 27 % off $ 22 $ 22 $ 30 27 % off With the MyQ Chamberlain Smart Garage Control, you can open and close your
garage door from any location using your smartphone. $22 at Amazon

Aqara has a slew of deals on everything from smart switches and plugs to motion sensors and light strips, most of which will work with Matter through an Aqara
hub and some of which are at their lowest price ever. (The powerful yet complicated FP2 presence sensor is just $64.99 with the on-page coupon.) Check out the
Aqara deal page for all the markdowns.

Update October 11th, 2PM ET: Added additional deals.
</item 25>

<item 26>
5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31T02:30:32+00:00)
Google pays big bucks to be everywhere so that it can take in all the data and be the best search engine across different companies’ devices, said Pichai,
according to The Verge.

Google understood the value of defaults very early on. U.S. Justice Department lawyer Meagan Bellshaw showed Pichai a 2007 email from a Google product strategy
meeting containing data showing that when people changed their browser homepage to Google, they did 15% more Google searches. When they switched away, their
Google searches dropped 27%.

“Nitin argues that focusing on homepage market share is one of the most effective things we can do to make gains in search market share,” read an email that
summarized the meeting and was sent to Pichai, as well as other Google leaders, according to The Verge.

The amount that Google spent on homepage market share has been a fixing point in the trial.
</item 26>

<item 27>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The example given was replacing a search for “children’s clothing” with “NIKOLAI-brand kidswear”. Loading Google rejected this in very strong terms, saying the
piece was misleading and inaccurate while denying ever altering search terms. Wired removed the article for not meeting its standards, but the degree to which
it was shared on social media and boosted in write-ups at other outlets shows just how willing people are to accept foul play on Google’s part. A suspicion of
privacy invasion and inappropriate data handling follows the company at all times.

Grey herself is a former vice-president at DuckDuckGo, a privacy-focused company founded explicitly to counter giants such as Google. She admits that she may
have misinterpreted the evidence, but maintains that Google manipulates Search to maximise ad revenue. So what does Google say? In a post on X, Google’s
official search liaison, Danny Sullivan, said ad systems do not affect the organic results, i.e. the list of blue links in search results that are not
sponsored.
</item 27>

<item 28>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
and onto your wall. Just grab a level to make sure you put them on straight!

The Google Nest Hub Max has a nice big screen and slim, powerful speakers to match. It's our favorite smart display for a variety of reasons, from how nicely it
doubles as a photo frame to how great it is as a kitchen assistant.

Best Prime Day Home, Apparel, and Personal Care Deals

Therabody Smart Goggles Photograph: Therabody

Therabody's Smart Goggles (9/10, WIRED Recommends) use heat, vibrations, and light pressure to massage your eyes and temples. The app lets you customize
sessions and track your heart rate to help reduce stress and anxiety. It feels amazing, but it's very expensive—all Therabody products are—and I noticed a small
hole in the eye pad after a while. It hasn't gotten bigger, but it's worth noting. We're testing Gravity's competing eye massager right now.
</item 28>

<item 29>
Beeper reversed engineered iMessage to bring blue bubble texts to Android users (TechCrunch, 2023-12-05T15:00:57+00:00)
The startup says that it’s able to keep costs down by targeting a wider market that includes Android, iPhone, Mac, Windows and Linux.

However, Beeper also has venture capital to lean on, with $16 million raised to date through its Series A, led by Garry Tan of Initialized Capital, now
president and CEO at Y Combinator. Other backers include SV Angel, Samsung Next, Liquid2 Ventures, Niv Dror from Shrug Capital, Kevin Mahaffey and others.
Beeper is a 25-person distributed team, while Migicovsky is based in Palo Alto.

Asked if Samsung’s investment means the company could be interested in a later acquisition, Migicovsky only responded “no comment.”

“They have been very supportive,” he added.

Beeper Mini is available to the public today on Google Play Store.

Additional reporting by Zack Whittaker.

Correction, 12/5/23, 2:55 PM ET: the price of Beeper Mini was listed incorrectly in one part of the article.
</item 29>

<item 30>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Google learned from its previous generations of earbuds and made the best model yet with the Pros; they have improved sound quality, a comfortable design with
reliable touch controls and good noise cancellation and battery life.

Google Pixel Tablet

The Google Pixel Tablet is on sale for an all-time low of $399 at several retailers, including Amazon, Target, Best Buy and Google's own online store. That's
$100 off the 11-inch slate's list price and $10 less than the deal we saw during Amazon's Prime Big Deal Days sale last month. We gave the Pixel Tablet a review
score of 85 earlier this year: Its crisp LCD display, clean software and solid Tensor G2 chip make it a solid Android tablet in its own right, but its biggest
selling point is the charging speaker dock that comes with it. Plop the Pixel Tablet onto that and it becomes a Nest Hub Max-style smart display and smart home
hub.
</item 30>

<item 31>
The restaurant nearest Google (The Verge, 2023-10-26T13:00:00+00:00)
Google’s public documentation says it uses three categories to rank results that are local to a searcher: relevance, distance, and prominence. To improve local
ranking, Google encourages businesses to provide a trove of information on their profile. Owners should have basics like updated hours of operation and accurate
location details, but they should also respond to reviews, add photos, and even post individual items in stock to their Google page.

“I don’t think they’re really great marketing campaigns”

The prominence measure in Maps includes data from the web — links to the business, how the business ranks in traditional search, and press coverage, for
example. In this way, SEO impacts how a business appears in local search results, and news articles and links are one way Google tries to determine the
relevance of a page. (It’s why reporters’ inboxes are overrun with spammy requests to buy “guest posts” on our sites from marketers.)
</item 31>

<item 32>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
This 32-inch display has built-in apps and allows you to access streaming services, just like you would on a smart TV. It can also act as a smart home hub,
showing you your smart camera feeds and more. This discounted model is the updated 2023 version of the monitor that launched at CES 2022.

Google Indoor Nest Security Cam

A slew of Google Nest home security devices are still on sale the day after Prime, including the battery-powered Nest Cam that can go inside or outside your
home. Typically priced at $180, the security cam dipped down to $120 for Amazon's October Prime Day event. The Nest Cam works with smart speakers and displays
enabled with Alexa or the Google Assistant and can last up to seven months depending on how much activity it picks up. Its weather-resistant build and magnetic
mount should make it easy to install on most surfaces. It sends live alerts to your phone and will even allow for on-demand check-ins without a subscription,
though it only stores the last three hours for free.
</item 32>

<item 33>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
On sale for just $16 on Amazon, a 36 percent savings, it has two waterproof outlets that work with Alexa and Google Home.

is a great option for automating your outdoor holiday lights. On sale for just $16 on Amazon, a 36 percent savings, it has two waterproof outlets that work with
Alexa and Google Home. If you’re looking for Apple Home support on an outdoor plug, the Meross Outdoor Smart Plug is compatible with Apple Home and is a
two-socket plug that works over Wi-Fi. It’s on sale for $21.75 at Amazon.

is compatible with Apple Home and is a two-socket plug that works over Wi-Fi. It’s on sale for $21.75 at Amazon. The Meross smart garage door controller is down
to $39.99 on Amazon. This lets you control your garage door from anywhere and works with Amazon Alexa, Google Home, and Apple Home. It can work with Liftmaster
and Chamberlain doors with a simple add-on accessory.
</item 33>

<item 34>
The people who ruined the internet (The Verge, 2023-11-01T13:00:00+00:00)
Looking back on all that had changed around what first attracted people to Google, from the introduction of ads to the efforts to keep users within the universe
of Google products, this seemed to be the last straw.

The second major reason why Google results feel different lately was, of course, SEO — specifically, the obnoxious-kid-refusing-to-behave-in-class kind of SEO.

“SEO that goes against Google’s guidelines, it’s not new,” Ray explained. A decade ago, it used to be called “black hat” SEO, in comparison to the search
engine-approved “white hat” tactics. And Google has, as Sullivan and many SEOs told me, gotten better over time at catching SEOs playing tricks on the
algorithm.
</item 34>

<item 35>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
What’s particularly great about this strip, though, is that it supports the newer Matter protocol, which allows you to control the lights with a wide array of
smart home platforms.

Govee LED Strip Light M1 Matter $ 45 $ 60 25 % off $ 45 $ 45 $ 60 25 % off The customizable Govee M1 Matter Compatible LED Strip Light is 6.56 feet long and can
display millions of colors and shades of white. You can also use it to create light patterns that sync with music. $45 at Amazon$48 at Govee

Though they launched last year, Google’s flagship wireless earbuds continue to impress us with their terrific sound quality and good noise cancellation, which
is why they’re one of our favorite pairs of wireless earbuds. We’re also fans because of all the other perks they offer, like multipoint connectivity, long
battery life, and a good transparency mode.
</item 35>

<item 36>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
The Hue Bridge can be updated to support Matter. The ridiculously fun Yeelight Cube smart lamp is 40 percent off today, $54 at Amazon, with an on-page coupon.
You can also get $15 off additional cubes (regularly $60.99) to complete the modular RGB lamp. The Matter-compatible Cube lamp can double as a digital clock
face, ambient light, RGB color bonanza, or any variation of lighting fun using its interchangeable panel, dot matrix, or spotlight cubes.

Rachio Smart Sprinkler Controller $ 116 $ 150 23 % off $ 116 $ 116 $ 150 23 % off This smart sprinkler controller will stop your irrigation from running before,
during, or after a rainstorm, saving you money and the planet some resources. It’s at one of its lowest-ever prices right now and is super easy to install and
set up. $116 at Amazon

The Wi-Fi Kasa smart outdoor plug is a great option for automating your outdoor holiday lights.
</item 36>

<item 37>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
If you often use Amazon and plan on picking up new PS5 games, renewing a PlayStation Plus subscription or buying any other content through the PlayStation Store
anyway, it's effectively a bit of free money.

Blink Mini (2-pack)

A two-pack of Blink Mini security cameras has dropped to $40 for Prime Day. That's about $10 more than they went for last Prime Day, but still a decent 38
percent discount. While these cameras are wired, they have most of the same features as the standard wireless Blink cameras including 1080p video recordings and
support for two-way talk and motion alerts.

Google Indoor Nest Security Cam

A slew of Google Nest home security devices are on sale, including the battery-powered Nest Cam that can go inside or outside your home. Typically priced at
$180, the security cam is down to $120 for Amazon's October Prime Day event. The Nest Cam works with smart speakers and displays enabled with Alexa or the
Google Assistant and can last up to seven months depending on how much activity it picks up.
</item 37>

<item 38>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
Some critics, including Megan Grey, contend that Google uses semantic keyword matching to make searches less precise on purpose, which widens the pool of
content served and increases auctions for its ads. The quality tests, then, would ensure that the systems were still returning results that were justifiably
related to the input.
</item 38>

<item 39>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
The Tapo is an RGBWIC gradient light strip with color and tunable white light, dimming, and music sync, and it works over Wi-Fi, so doesn’t need a hub. Read my
review. $35 at Amazon

The quirky SwitchBot smart lock is just $78.99 on Amazon, a 20 percent savings. It’s a great way to add smarts to any existing door lock without even pulling
out a screwdriver. Add the SwitchBot Hub 2, and it will also work with Matter. Read my review.

is just $78.99 on Amazon, a 20 percent savings. It’s a great way to add smarts to any existing door lock without even pulling out a screwdriver. Add the
SwitchBot Hub 2, and it will also work with Matter. Read my review. The newer Google Nest Thermostat is $40 off, selling for $89.99 at Amazon. This shiny
thermostat doesn’t have the advanced learning features of the original Nest, but it gets the basics right.
</item 39>

<item 40>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
Read my review. Google’s Nest Cam with floodlight is $80 off at Amazon, selling for $199.99. This is one of the only floodlight cameras that offers 24/7
recording. It also has on-device AI processing, so it’s quick to tell you if it spots a person, animal, or vehicle. Read my review.

Arlo Essential Spotlight Camera $ 130 $ 350 63 % off $ 130 $ 130 $ 350 63 % off Arlo’s budget line of smart security cameras is a real bargain at $130 for
three, $44 each. They work over Wi-Fi, so they don’t need a hub (although you can connect to an Arlo base station for local storage and Apple Home support).
While only 1080p, they have great video quality, a built-in siren and spotlight, plus excellent smart alert features (although you’ll need to pay a monthly
subscription).
</item 40>

<item 41>
Epic v. Google, explained (The Verge, 2023-11-05T11:00:00+00:00)
But if you do want to see a vision of a future that Epic would accept, look no further than this letter it sent to state attorneys general — laying out a
settlement that would basically prohibit Google from doing the anticompetitive things that Epic claims it did.

There’s also this tweet from Sweeney:

Google wouldn’t tell The Verge if it’s offered Epic any kind of settlement yet.

Why if I just want the dirty laundry on both these companies? You promised dirt...

Oh, it could get good.

The allegations made before trial suggest Google was playing loads of dirty tricks with names like “Project Hug,” “Project Agave,” and “Project Banyan”, with
Epic claiming it’s seen evidence Google was paying off game developers and phone makers not to abandon its app store — to the tune of hundreds of millions of
dollars. Google allegedly even toyed with the idea of buying Epic to keep Fortnite from inspiring other game developers to abandon ship.

Plus, there’s evidence Google deleted potentially incriminating messages to keep them out of a court’s hands.
</item 41>

<item 42>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
What about Google’s One VPN?

As of early 2023, Google One subscriptions include access to the company’s VPN. It works similarly to other VPNs on our list, hiding your online activity from
network operators. Google One subscribers can access the VPN in 22 countries on Android, iOS, Windows and Mac devices, and they can share VPN access with up to
five people who are on their One plans. We have not fully tested the Google One VPN yet, but we will add it to this list if we feel it is.

Update November 10, 2024: This story was updated after publishing to remove mention of PPTP, a protocol that Consumer Reports' Yael Grauer notes "has serious
security flaws."
</item 42>

<item 43>
5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31T02:30:32+00:00)
The amount that Google spent on homepage market share has been a fixing point in the trial. Earlier this month, the CEOs of Microsoft and DuckDuckGo testified
that their search engines would have been far more successful, even competitive with Google, had they been able to make similar deals with Apple. Microsoft CEO
Satya Nadella even said he was willing to spend $15 billion per year to get Bing into Apple’s default search, per The Information.

Google agreed not to promote Chrome to Safari users

As part of its search deal with Apple, Google agreed not to promote Chrome to Safari users, reports Bloomberg. Google would have been able to do this with
banners, pop-ups and other annoying means in other Google apps.

The agreement also meant that Apple never switched to a Google competitor or allowed users to choose their browser when setting up their iPhones.

Google tried to be preinstalled on iPhones

Pichai admitted to attempting to get Tim Cook to preinstall Google on every iOS device back in 2018, according to The Verge.
</item 43>

<item 44>
Patterns of Surface Warming Matter for Climate Sensitivity (Eos: Earth And Space Science News, 2023-10-31T12:03:09+00:00)
Author Information

Maria Rugenstein (maria.rugenstein@colostate.edu), Colorado State University, Fort Collins; Mark Zelinka, Lawrence Livermore National Laboratory, Livermore,
Calif.; Kristopher B. Karnauskas, University of Colorado Boulder; Paulo Ceppi, Imperial College London, London; and Timothy Andrews, Met Office Hadley Centre,
Exeter, U.K.

Citation: Rugenstein, M., M. Zelinka, K. B. Karnauskas, P. Ceppi, and T. Andrews (2023), Patterns of surface warming matter for climate sensitivity, Eos, 104,
https://doi.org/10.1029/2023EO230411. Published on 31 October 2023.

Text © 2023. The authors. CC BY-NC-ND 3.0

Except where otherwise noted, images are subject to copyright. Any reuse without express permission from the copyright owner is prohibited.
</item 44>

<item 45>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
It is also the only thermostat that works with the new smart home standard, Matter, so it's compatible with every major smart home platform, including Apple
Home. Read our review.

Ecobee Smart Thermostat Premium $ 210 $ 250 16 % off $ 210 $ 210 $ 250 16 % off The Ecobee Smart Thermostat Premium does a lot. As well as adjusting your HVAC
intelligently based on whether you’re home or away and / or where you are in your home, it’s also an indoor air quality monitor, smart speaker (Amazon’s Alexa
or Apple’s Siri), and a hub for Ecobee’s smart security system. $210 at Amazon

A starter kit of the excellent Philips Hue color and white ambiance light bulbs (60W) and a Hue Bridge is $55 off, down to $75.99 at Amazon. The Hue Bridge can
be updated to support Matter.

(60W) and a Hue Bridge is $55 off, down to $75.99 at Amazon.
</item 45>

<item 46>
5 things we learned so far about the Google antitrust case (TechCrunch, 2023-10-31T02:30:32+00:00)
Google CEO Sundar Pichai testified Monday in the U.S. government’s antitrust trial against the company. The executive defended Google’s business tactics,
including its deal with Apple and other partners to make Google the default search engine.

The lawsuit stems from a 2020 antitrust claim over Google’s dominance in the online search market. The claim is separate from one filed in January by the
Department of Justice, along with eight states including New York, California and Colorado, that aims to “halt Google’s anticompetitive scheme, unwind Google’s
monopolistic grip on the market and restore competition to digital advertising.”

The government has argued that Google uses its platforms and deals with partners to block out any competition in search or advertising, thus hindering
competitors from accessing the data they’d need to improve their products.

Google argues that it’s just doing business. Everybody wants Google as the default engine because it’s the best. That doesn’t make its actions illegal, the
company says.
</item 46>

<item 47>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Trend 4: Initiatives promoting interoperability of digital twins across systems from different vendors

Agreement on integration standards among the various digital twin technology providers is crucial for building cross-system digital twins. With standards,
manufacturers can offer services that can be applied to unique situations with other digital twin technology and software.

Recognizing this, countries and industry organizations have taken several steps to address this need:

Plattform Industrie 4.0 and CESMII

Plattform Industrie 4.0 and the Clean Energy Smart Manufacturing Innovation Institute (CESMII) partnered to establish standards for manufacturers in Germany and
the United States to better enable smart, sustainable competition. The partnership addressed similar challenges related to Industry 4.0 and Smart Manufacturing.
</item 47>

<item 48>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
“This lawsuit simply ignores how intensely competitive and dynamic the technology industry is today.” Walker also points out that, when faced with a situation
where Google is not the default, users tend to spend some effort putting Google back in charge. When Mozilla made Yahoo! the default on Firefox, most users
changed it to Google. And when people set up a Windows device for the first time they frequently sidestep the Microsoft default — “Google” was the number one
search query on Bing in 2021 — despite Microsoft making that very annoying to do. This is a compelling point, and many of us will be well accustomed to dodging
all of Microsoft’s pleading while trying to get Chrome and Google set as defaults whenever we set up a new PC. But all of these arguments do ignore the fact
that Google and its competitors are not on an even playing field. The question remains, why do users prefer Google?
</item 48>

<item 49>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$50 at Best Buy

Google Nest Hub (second-gen) $ 60 $ 100 40 % off $ 60 $ 60 $ 100 40 % off The second-gen Nest Hub is Google’s smallest smart display, with a seven-inch
touchscreen that can automatically adjust itself to the lighting in your room. What’s new in the latest version is its ability to automatically track your sleep
patterns with its Soli radar chip. Read our review. $60 at Walmart

The best gaming deals

Sony InZone H9 $ 245 $ 300 18 % off $ 245 $ 245 $ 300 18 % off The H9 is at the top end of Sony’s InZone gaming headsets. It features active noise cancellation,
compatibility with both PCs and the PlayStation 5, and can simultaneously connect to two devices (one over 2.4GHz wireless and one over Bluetooth).
</item 49>

<item 50>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Google Pixel Tablet

Photo by Cherlynn Low / Engadget Google Pixel Tablet $409 $499 Save $90 The 11-inch Pixel Tablet comes with a charging speaker dock that allows it to double as
a smart home hub. This deal marks a new all-time low. $409 at Amazon

The 128GB Google Pixel Tablet is down to $409, which is $90 off and a new low. The 256GB model is also on sale for $509. While we think Samsung’s Galaxy Tab S9
works better purely as a tablet, Google’s 11-inch slate still gets you a sharp LCD display, a speedy Tensor G2 chip and an easy-to-hold design that weighs just
over a pound. Its big hook, however, is that it can attach to an included charging speaker dock and double as a Nest Hub Max-style smart display. Android still
isn’t as optimized for large screens as iPadOS, but if that extra functionality sounds useful to you, the Pixel Tablet is worth a look.
</item 50>
=== END ITEM id=45c768129437f583 ===
