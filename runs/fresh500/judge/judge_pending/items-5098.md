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

=== ITEM id=262956372bf7d173 ===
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
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
This 32-inch display has built-in apps and allows you to access streaming services, just like you would on a smart TV. It can also act as a smart home hub,
showing you your smart camera feeds and more. This discounted model is the updated 2023 version of the monitor that launched at CES 2022.

Google Indoor Nest Security Cam

A slew of Google Nest home security devices are still on sale the day after Prime, including the battery-powered Nest Cam that can go inside or outside your
home. Typically priced at $180, the security cam dipped down to $120 for Amazon's October Prime Day event. The Nest Cam works with smart speakers and displays
enabled with Alexa or the Google Assistant and can last up to seven months depending on how much activity it picks up. Its weather-resistant build and magnetic
mount should make it easy to install on most surfaces. It sends live alerts to your phone and will even allow for on-demand check-ins without a subscription,
though it only stores the last three hours for free.
</item 1>

<item 2>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
Google learned from its previous generations of earbuds and made the best model yet with the Pros; they have improved sound quality, a comfortable design with
reliable touch controls and good noise cancellation and battery life.

Google Pixel Tablet

The Google Pixel Tablet is on sale for an all-time low of $399 at several retailers, including Amazon, Target, Best Buy and Google's own online store. That's
$100 off the 11-inch slate's list price and $10 less than the deal we saw during Amazon's Prime Big Deal Days sale last month. We gave the Pixel Tablet a review
score of 85 earlier this year: Its crisp LCD display, clean software and solid Tensor G2 chip make it a solid Android tablet in its own right, but its biggest
selling point is the charging speaker dock that comes with it. Plop the Pixel Tablet onto that and it becomes a Nest Hub Max-style smart display and smart home
hub.
</item 2>

<item 3>
The best VPN services for 2023 (Engadget, 2023-10-16T16:18:17+00:00)
What about Google’s One VPN?

As of early 2023, Google One subscriptions include access to the company’s VPN. It works similarly to other VPNs on our list, hiding your online activity from
network operators. Google One subscribers can access the VPN in 22 countries on Android, iOS, Windows and Mac devices, and they can share VPN access with up to
five people who are on their One plans. We have not fully tested the Google One VPN yet, but we will add it to this list if we feel it is.

Update November 10, 2024: This story was updated after publishing to remove mention of PPTP, a protocol that Consumer Reports' Yael Grauer notes "has serious
security flaws."
</item 3>

<item 4>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
It can work with Liftmaster and Chamberlain doors with a simple add-on accessory.

MyQ Chamberlain Smart Garage Control $ 22 $ 30 27 % off $ 22 $ 22 $ 30 27 % off With the MyQ Chamberlain Smart Garage Control, you can open and close your
garage door from any location using your smartphone. $22 at Amazon

Aqara has a slew of deals on everything from smart switches and plugs to motion sensors and light strips, most of which will work with Matter through an Aqara
hub and some of which are at their lowest price ever. (The powerful yet complicated FP2 presence sensor is just $64.99 with the on-page coupon.) Check out the
Aqara deal page for all the markdowns.

Update October 11th, 2PM ET: Added additional deals.
</item 4>

<item 5>
Digital twin market: Analyzing growth and 4 emerging trends (Iot Business News, 2023-11-18T16:01:30+00:00)
Trend 4: Initiatives promoting interoperability of digital twins across systems from different vendors

Agreement on integration standards among the various digital twin technology providers is crucial for building cross-system digital twins. With standards,
manufacturers can offer services that can be applied to unique situations with other digital twin technology and software.

Recognizing this, countries and industry organizations have taken several steps to address this need:

Plattform Industrie 4.0 and CESMII

Plattform Industrie 4.0 and the Clean Energy Smart Manufacturing Innovation Institute (CESMII) partnered to establish standards for manufacturers in Germany and
the United States to better enable smart, sustainable competition. The partnership addressed similar challenges related to Industry 4.0 and Smart Manufacturing.
</item 5>

<item 6>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
It is also the only thermostat that works with the new smart home standard, Matter, so it's compatible with every major smart home platform, including Apple
Home. Read our review.

Ecobee Smart Thermostat Premium $ 210 $ 250 16 % off $ 210 $ 210 $ 250 16 % off The Ecobee Smart Thermostat Premium does a lot. As well as adjusting your HVAC
intelligently based on whether you’re home or away and / or where you are in your home, it’s also an indoor air quality monitor, smart speaker (Amazon’s Alexa
or Apple’s Siri), and a hub for Ecobee’s smart security system. $210 at Amazon

A starter kit of the excellent Philips Hue color and white ambiance light bulbs (60W) and a Hue Bridge is $55 off, down to $75.99 at Amazon. The Hue Bridge can
be updated to support Matter.

(60W) and a Hue Bridge is $55 off, down to $75.99 at Amazon.
</item 6>

<item 7>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
You can read our reviews of the Arc, Beam, Ray, Roam and Era 100 for more details on what to expect from those devices. Generally speaking, we like Sonos
speakers for delivering relatively clean and balanced sound and a straightforward app that lets you connect to numerous music services. Their main appeal,
however, is their ability to link up with the company's other devices in one connected audio system. Deals on any Sonos gear are fairly uncommon, so this is a
good chance to save if you're looking to build out your own system. Sonos says this sale will run through November 27.

Google Nest Thermostat

Google’s Nest Thermostat is on sale for $90 right now, which is $40 off and close to a record low. It’s a pared-down version of the Nest Learning Thermostat,
but it has plenty of smart features and should help you save on energy costs over time.
</item 7>

<item 8>
The best anti-Prime Big Deal Day deals (The Verge, 2023-10-10T22:24:13+00:00)
$50 at Best Buy

Google Nest Hub (second-gen) $ 60 $ 100 40 % off $ 60 $ 60 $ 100 40 % off The second-gen Nest Hub is Google’s smallest smart display, with a seven-inch
touchscreen that can automatically adjust itself to the lighting in your room. What’s new in the latest version is its ability to automatically track your sleep
patterns with its Soli radar chip. Read our review. $60 at Walmart

The best gaming deals

Sony InZone H9 $ 245 $ 300 18 % off $ 245 $ 245 $ 300 18 % off The H9 is at the top end of Sony’s InZone gaming headsets. It features active noise cancellation,
compatibility with both PCs and the PlayStation 5, and can simultaneously connect to two devices (one over 2.4GHz wireless and one over Bluetooth).
</item 8>

<item 9>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
and onto your wall. Just grab a level to make sure you put them on straight!

The Google Nest Hub Max has a nice big screen and slim, powerful speakers to match. It's our favorite smart display for a variety of reasons, from how nicely it
doubles as a photo frame to how great it is as a kitchen assistant.

Best Prime Day Home, Apparel, and Personal Care Deals

Therabody Smart Goggles Photograph: Therabody

Therabody's Smart Goggles (9/10, WIRED Recommends) use heat, vibrations, and light pressure to massage your eyes and temples. The app lets you customize
sessions and track your heart rate to help reduce stress and anxiety. It feels amazing, but it's very expensive—all Therabody products are—and I noticed a small
hole in the eye pad after a while. It hasn't gotten bigger, but it's worth noting. We're testing Gravity's competing eye massager right now.
</item 9>

<item 10>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
That’s not bad considering Google’s first-gen smartwatch retailed for $349.99 when it first launched a little over a year ago.

The first-gen Pixel Watch may not be as capable as the new Google Pixel Watch 2, but they have a number of strengths in common. Both offer health and
fitness-tracking features powered by Fitbit, allowing you to enjoy special features like FDA-cleared EKGs. The wearables also support Google services like
Google Assistant and Google Wallet. And now, thanks to the new Wear OS 4 update, you get access to the Google Calendar app, Gmail, and the new Safety Check
feature introduced with the new wearable.

There are some trade-offs, though. The Pixel Watch 2 offers superior battery life, whereas the last-gen model struggles to last a full day. The newer wearable
also sports some new tricks, including Sleep Profiles, abnormal heart rate tracking, and nightly SpO2 features.
</item 10>

<item 11>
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
</item 11>

<item 12>
The 26 best Amazon Prime Day deals you can still shop for today (Engadget, 2023-10-12T15:44:16+00:00)
Right now it's on sale for $60, but an on-page 15 percent coupon brings it back to that Prime Day low. This device has a strap on its back that works well on
belts, backpacks, or even bike handlebars, so it’s easy to take on the road. And "on the go" is where the StormBox Micro 2 performs best, as it’s more about
portable volume than pure fidelity.

Google Nest Wi-Fi Pro 6E

The Google Nest Wi-Fi Pro 6E is holding strong at $300 right now for a pack of three routers. That's within a dollar of the lowest price it's sold for on
Amazon. It's one of the best Wi-Fi 6 router systems you can get at the moment thanks to its easy setup process, convenient Google Assistant integrations and
Matter and Thread support. If you're looking for a not-too expensive way to upgrade your home Wi-Fi system, and one that will take little time to set up,
Google's is the one to get.
</item 12>

<item 13>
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
</item 13>

<item 14>
Know the price-matching policies for Best Buy, Target, Walmart, and others (The Verge, 2023-10-25T22:03:19+00:00)
Although GameStop only mentioned Amazon in the tweet, others have reported that the store will price-match items purchased from Target and elsewhere.

Google will match online pricing from select retailers — specifically Amazon, Best Buy, Walmart, B&H Photo, and Target — if a request is made within the
standard return period. It doesn’t, however, match preorder pricing from other retailers or carrier deals. The product also must be identical, right down to the
color and configuration, and must be in stock. Plus, you need to provide a public link to the promo page or product listing to verify the rival’s price.

You may also get the difference if a product purchased from the Google Store lowers in price within the standard return period. To get the price match or
correction, contact Google.

The Home Depot will match the price of identical, in-stock products from other retailers, except for membership-based wholesalers.
</item 14>

<item 15>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
Nevertheless, if you’re comfortable with these omissions, the first-gen model is still a good wearable to buy at this price.

Google Pixel Watch $ 200 $ 350 43 % off $ 200 $ 200 $ 350 43 % off Google’s first in-house smartwatch has a beautiful domed display and native Fitbit
integration for health tracking. The 41mm wearable comes with six months of Fitbit Premium and three months of YouTube Music. Verge readers can buy the wearable
at Wellbots for $199.99 when they use coupon code VERGEPIX80 at checkout. $200 at Wellbots

In case you missed it, you can still buy a couple of Blink security cameras and video doorbells for about half the price, which translates to some pretty good
deals on Blink Mini cameras and other gadgets.
</item 15>

<item 16>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
They deliver even more value to Pixel phone owners as well, who can enjoy exclusive access features like head tracking spatial audio and Google’s Clear Calling,
which reduces background noise during calls.

Google’s Pixel Buds Pro $ 117 $ 200 42 % off $ 117 $ 117 $ 200 42 % off Google’s Pixel Buds Pro are the company’s first earbuds to include active noise
cancellation. They combine impressive sound, great battery life, and good comfort — all without the connection issues of earlier models. And right now, Verge
readers can pick them up at Wellbots for $116.99 ($83 off) with offer code VERGE83. $117 at Wellbots

Speaking of Google gadgets, right now Verge readers can save an extra $80 on the already discounted Google Pixel Watch when they use promo code VERGEPIX80 at
Wellbots, which drops the checkout price to $199.99.
</item 16>

<item 17>
Govee’s colorful LED light strips are on sale just in time for Halloween (The Verge, 2023-10-28T16:40:43+00:00)
What’s particularly great about this strip, though, is that it supports the newer Matter protocol, which allows you to control the lights with a wide array of
smart home platforms.

Govee LED Strip Light M1 Matter $ 45 $ 60 25 % off $ 45 $ 45 $ 60 25 % off The customizable Govee M1 Matter Compatible LED Strip Light is 6.56 feet long and can
display millions of colors and shades of white. You can also use it to create light patterns that sync with music. $45 at Amazon$48 at Govee

Though they launched last year, Google’s flagship wireless earbuds continue to impress us with their terrific sound quality and good noise cancellation, which
is why they’re one of our favorite pairs of wireless earbuds. We’re also fans because of all the other perks they offer, like multipoint connectivity, long
battery life, and a good transparency mode.
</item 17>

<item 18>
Is Google Search better than the rest? And is that fair? (The Age, 2023-10-22T18:00:00+00:00)
The example given was replacing a search for “children’s clothing” with “NIKOLAI-brand kidswear”. Loading Google rejected this in very strong terms, saying the
piece was misleading and inaccurate while denying ever altering search terms. Wired removed the article for not meeting its standards, but the degree to which
it was shared on social media and boosted in write-ups at other outlets shows just how willing people are to accept foul play on Google’s part. A suspicion of
privacy invasion and inappropriate data handling follows the company at all times.

Grey herself is a former vice-president at DuckDuckGo, a privacy-focused company founded explicitly to counter giants such as Google. She admits that she may
have misinterpreted the evidence, but maintains that Google manipulates Search to maximise ad revenue. So what does Google say? In a post on X, Google’s
official search liaison, Danny Sullivan, said ad systems do not affect the organic results, i.e. the list of blue links in search results that are not
sponsored.
</item 18>

<item 19>
The best Prime Day smart home deals (The Verge, 2023-10-10T20:12:26+00:00)
The Tapo is an RGBWIC gradient light strip with color and tunable white light, dimming, and music sync, and it works over Wi-Fi, so doesn’t need a hub. Read my
review. $35 at Amazon

The quirky SwitchBot smart lock is just $78.99 on Amazon, a 20 percent savings. It’s a great way to add smarts to any existing door lock without even pulling
out a screwdriver. Add the SwitchBot Hub 2, and it will also work with Matter. Read my review.

is just $78.99 on Amazon, a 20 percent savings. It’s a great way to add smarts to any existing door lock without even pulling out a screwdriver. Add the
SwitchBot Hub 2, and it will also work with Matter. Read my review. The newer Google Nest Thermostat is $40 off, selling for $89.99 at Amazon. This shiny
thermostat doesn’t have the advanced learning features of the original Nest, but it gets the basics right.
</item 19>

<item 20>
The 53 best Black Friday deals we could find at Amazon, Walmart, Target and more (Engadget, 2023-11-19T15:13:23+00:00)
We gave that one a score of 83 back in 2021, though our review found the Echo Show 8 to be a better value for most.

Google Nest Hub

If you're partial to the Google Assistant, Google's Nest Hub is also on sale for $50 at Target and Walmart. That's $10 higher than its all-time low but still
$50 off Google's list price. The Nest Hub is the top overall pick in our smart display buying guide, and we gave it a review score of 89 back in 2021. It has a
7-inch screen, so it's a bit bigger than the Echo Show 5 but should still be compact enough to fit neatly in a bedroom or small office. While it lacks a
built-in camera, that may be a selling point for those who especially sensitive to their privacy (though no smart display is truly privacy-conscious).
</item 20>
=== END ITEM id=262956372bf7d173 ===

=== ITEM id=870111d79df30e62 ===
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
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Shikhar Dhawan scored a blistering 117 runs off 109 balls, with Virat Kohli joining in with 82 runs off 77 balls. In the second innings, Indian bowlers bowled
out the Australian side within 316 runs, with Bhuvneshwar Kumar and Jasprit Bumrah picking up three wickets and Yuzvendra Chahal picking two as India won the
match by 36 runs.

2023, 5th Match, ICC Cricket World Cup, Chennai

The most recent clash between these two sides happened in this World Cup. Australia won the toss, chose to bat first, and posted a target of 200 runs as they
were bowled in 49.3 overs. David Warner scored 41 runs off 52 balls, and Steven Smith scored 46 runs off 71 balls in that innings.
</item 2>

<item 3>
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
</item 3>

<item 4>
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
</item 4>

<item 5>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
India set a target of 248 runs after being bowled out in 55.5 overs. Yashpal Sharma scored 40 off 40 for India in that innings. Jeff Thompson and Rodney Hogg
picked up three wickets each for Australia.

Australia crumbled within 129 runs, with Roger Binny and Madan Lal picking up four wickets for India. India went on to win their first-ever ODI World Cup,
defeating the West Indies in the final.

1987, Match 3, Reliance World Cup, Chennai

This was the first time the World Cup was hosted outside of England. This was one of the closest matches that have been played between these two sides, as
Australia won the match by just one run. After batting first, Australia posted a target of 271 runs courtesy of a 110-run off-141-ball knock by Geoff Marsh.
</item 5>

<item 6>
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
</item 6>

<item 7>
‘So used to seeing us winning’: Healy denies Aussie era ending after India loss, calls for more Tests (The Roar | Sports Writers Blog,
2023-12-24T22:28:25+00:00)
Alyssa Healy has rejected any suggestion Australia’s stranglehold on international women’s cricket is slipping, saying their Test loss to India is barely a blip
on the team’s record.

Australia stumbled to their first Test defeat to India by eight wickets in Mumbai on Sunday, after being outplayed by the hosts in foreign spinning conditions.

The loss comes after one of the more difficult periods for the Australian side in the past six years, with the retirements of Meg Lanning and Rachael Haynes.

Facebook Twitter Whatsapp Reddit Email Share

After winning their fourth straight global ICC event earlier this year in the 50-over World Cup, Australia retained the Ashes via a drawn multi-format series in
England in July.

That tour included losing four of six white-ball matches, with Australia’s win in the Test enough to have them level on points with England and hold onto the
trophy.
</item 7>

<item 8>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Also Read: ICC Cricket World Cup 2023 Prize Money: How much finalists, semi-finalists, and other teams will win at ODI World Cup

Also Read: ICC ODI Cricket World Cup 2023, Winners List from 1975 to 2023: A look back to the history of the ODI World Cup

Plenty of wounds are still to be healed for India, as the defeat in the 2003 final against Australia still feels fresh. It is only time to tell if the Aussies
will repeat history or if it will be India who will write history by winning their third ODI World Cup.
</item 8>

<item 9>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Australia posted a target of 329 runs, losing seven wickets in the process. Steven Smith scored a brilliant 105 runs off 93 balls, with Aaron Finch supporting
the innings with an 81-run knock of 116 balls. Umesh Yadav picked up four wickets for India. India crumbled within 233 runs in 46.5 overs. MS Dhoni was the
highest scorer for the Indian side in that match, with 65 runs off 65 balls.

James Faulkner picked up three wickets for Australia, with Mitchell Johnson and Mitchell Stark taking two wickets each.

Australia went all the way to lift their fifth ODI World Cup trophy, defeating New Zealand in the final.

2019, Match 14, ICC Cricket World Cup, The Oval

India took their revenge in this World Cup as they annihilated the Australian bowlers by posting a target of 353 runs in 50 overs.
</item 9>

<item 10>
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
</item 10>

<item 11>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
IND vs AUS Head-to-Head Record in ODI World Cup: It feels like a call back from the past, as two decades ago, these two goliaths—India and Australia—of the
cricketing world faced each other in the final of the ICC Men's ODI World Cup in Johannesburg, South Africa.

Also Read: India vs Australia World Cup Final Free Live Streaming: When and how to watch ICC World Cup 2023 Final IND vs AUS match live on Mobile apps, tv,
laptop, online

Once again, we are at the same stage as the two-time World Champions India will be locking horns against the five-time World Champions Australia for the finale
of the ICC Men's ODI World Cup 2023 on Sunday, November 19, at the Narendra Modi Stadium in Ahmedabad.
</item 11>

<item 12>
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
</item 12>

<item 13>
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
</item 13>

<item 14>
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
</item 14>

<item 15>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Mohammad Azharuddin scored a brilliant 93 runs off 102 balls for India.

1996, Match 19, Wills World Cup, Mumbai

This match can be considered one of the most exciting matches played between these two sides. Australia batted first and posted a target of 259 runs in 50
overs, courtesy of a brilliant 126 runs off 135 balls by Mark Waugh. Venkatesh Prasad and Venkatapathy Raju picked up two wickets each for India.

India batted well courtesy of Sachin Tendulkar, who made a brilliant 90 runs off 84 balls, along with Sanjay Manjrekar, who scored 62 runs off 91 balls.
However, India was bowled out within 242 runs in 48 overs. Damien Fleming took five wickets for Australia as Australia won the match by 16 runs.
</item 15>

<item 16>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Also Read: IND vs AUS World Cup 2023 Final: Weather Forecast, Pitch Report at Narendra Modi Stadium Ahmedabad ahead of India vs Australia clash

This is the fourth time that India has qualified for the ODI World Cup final, whereas for Australia, it is their eighth time. India faced Australia a total of
13 times in the ODI World Cups, with the Aussies dominating with eight wins. However, India has won the last two matches, most recently in the league fixture of
the 2023 World Cup in Chennai.
</item 16>

<item 17>
IND vs AUS Head-to-Head Record in ODI World Cup: Check India vs Australia match stats in World Cup Finals and ODI series (Zee Business,
2023-11-18T13:02:06+00:00)
Mohammad Azharuddin and Maninder Singh picked up three wickets for India.

1992, Match 12, Benson & Hedges World Cup, Brisbane

The game in which the rain spoiled not just the match but India's winning chances as they lost by just one run as revised target. Australia set a target of 237
runs in 50 overs, losing nine wickets in the process. Dean Jones scored 90 runs off 108 balls for Australia. Kapil Dev and Manoj Prabhakar picked up three
wickets each for India. In the second innings, rain interrupted play after 16.2 overs. The revised target was recalculated to 236 off 47 overs. India needed 5
runs off 4 balls. However, India was bowled out due to two run-outs on the very last ball. Mohammad Azharuddin scored a brilliant 93 runs off 102 balls for
India.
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
For India, Ravindra Jadeja picked up three wickets, along with Kuldeep Yadav and Jasprit Bumrah picking up two each.

India was in a terrible position at the start of the second innings as both of the openers got out for a duck, and India lost three wickets for just two runs.

However, two brilliant and sensible innings by KL Rahul and Virat Kohli, where they scored 97 runs off 115 balls and 85 runs off 116 balls, took India to shore
as India won the match by six wickets.

Also Read: 2023 ICC World Cup: Virat Kohli vs Australia; know the ODI batting records and stats

Catch the latest stock market updates here. For all other news related to business, politics, tech, sports, and auto, visit Zeebiz.com.
</item 19>

<item 20>
ICC World Cup 2023: India at Cricket World Cup semi-finals so far (Zee Business, 2023-11-11T19:12:00+00:00)
India, one of the favourites to win the World Cup, were very much on the path to victory till Mohammad Azharuddin, who top-scored with 64 runs was at the
crease.

But with the fall of his wicket, the Indian lower order collapsed like a house of placards as India lost the match by 35 runs.

1996 Wills World Cup, against Sri Lanka

The 1996 Cricket World Cup is known for Sri Lanka's emergence as a cricketing power on the horizon of world cricket and the beginning of Sachin Tendulkar's
extraordinary dominance in batting history.

Playing in the first semi-final at the Eden Gardens in Kolkata on March 13, India were favourites again, and they raised their hopes when they managed to
restrict Sri Lanka to 251 for 8 in 50 overs despite Man-of-the-Match Aravinda de Silva's 66 and Roshan Mahanama's 58.
</item 20>
=== END ITEM id=870111d79df30e62 ===
