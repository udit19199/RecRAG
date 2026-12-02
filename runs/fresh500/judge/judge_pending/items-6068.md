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

=== ITEM id=cfe375bd8e7d2cae ===
Gold sentences and facts:
Sentence 0: But given Amazon’s immense resources, you’re able to build factories, ground up.
  Fact 0.0: Given Amazon's immense resources, a person is able to build factories from the ground up.
Sentence 1: You can get this two-pack at Amazon for $15.99, so you can keep one at home and then put the other in a bag you bring around during everyday travels.
  Fact 1.0: A two-pack is available at Amazon for $15.99.
  Fact 1.1: The two-pack lets a buyer keep one at home and put the other in a bag brought around during everyday travels.
Sentence 2: During Prime Day this past summer, Amazon introduced invite-only deals—a system to help make it easier for Prime members to access deals that are expected to sell out quickly—and the company brought it back for Prime Big Deal Days.
  Fact 2.0: During Prime Day this past summer, Amazon introduced invite-only deals.
  Fact 2.1: The invite-only deals are a system to help Prime members access deals expected to sell out quickly.
  Fact 2.2: Amazon brought back the invite-only deals for Prime Big Deal Days.
Sentence 3: “Selling on Amazon is a life-changing opportunity and the amount of sellers that throw stones at the platform is astounding,” one user wrote.
  Fact 3.0: A user wrote that selling on Amazon is a life-changing opportunity.
  Fact 3.1: A user wrote that the amount of sellers that throw stones at the platform is astounding.

Retrieved items:
<item 1>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
You can get this two-pack of 100 W-ready, six-foot-long, USB-C-to-C cables at Amazon for $15.99.

Related The best Nintendo Switch accessories

Best power bank for your Steam Deck

Each Steam Deck console includes a 45 W USB-C wall adapter, so it’s a good idea to find a power bank that can meet that power level when you’re on the go.
Thankfully, some options exist that can do this. One thing to note during your search is that only batteries that support the PD 3.0 spec, including the two
options below, can recharge the Steam Deck at its fastest speed.

Related The best Steam Deck accessories

Best portable charger for your laptop

The number of laptops that can recharge via USB-C is growing, making it possible to use the same charger to refill your laptop as you do your phone or Nintendo
Switch. For instance, Apple’s entire MacBook lineup allows it, as do several popular Windows laptops, like the Dell XPS 13, Razer’s Blade gaming laptop, and
more.
</item 1>

<item 2>
Cruise hits the brakes on driverless, UAW makes progress and more EV backpedaling (TechCrunch, 2023-10-30T10:15:24+00:00)
After all, that would require Gogoro to set up a swapping network in those regions. But if so, it would signal a new revenue stream for the company, which has
been struggling to reach profitability amid softening demand and large investments into international expansion.

— Rebecca Bellan

Deal of the week

Well this is a fun one.

Flexport is in talks to acquire the technology of Convoy, the once buzzy digital freight startup that abruptly shuttered after failing to find a buyer. This
possible deal, which was reported by WSJ, didn’t have any other details, but it still made me raise an eyebrow.

Lest you forget, Flexport founder Ryan Petersen just took back the CEO title after his hand-picked successor was pushed out. Petersen’s big message has been
getting the company’s financial house back in order and has criticized former CEO Dave Clark of overspending, specifically around hiring and expanding too
quickly.
</item 2>

<item 3>
The 30 best Amazon Prime Day deals for October 2023 (Engadget, 2023-10-10T17:41:37+00:00)
Backbone says the USB-C models will work with Apple’s new iPhone 15 lineup as well.

Crucial MX500

The Crucial MX500 internal drive is on sale for $46 right now. It's been an Engadget favorite for a while thanks to its sequential read speeds of 560MB/s and a
standard 2.5-inch design that should make it easy to swap in for your desktop's or laptop's used-up drive.

Your October Prime Day Shopping Guide: See all of our Prime Day coverage. Shop the best Prime Day deals on Yahoo Life. Follow Engadget for Prime Day tech deals.
Learn about Prime Day trends on In The Know. Hear from Autoblog’s experts on the best Fall Prime Day deals for your car, garage, and home, and find Prime Day
sales to shop on AOL, handpicked just for you.
</item 3>

<item 4>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
There's even a built-in display to monitor stats like temperature and remaining battery percentage.

This heavy metal brick is a good option for charging laptops and smaller gadgets. It packs 20,000 mAh and supports a wide variety of fast charging standards.
There is one USB-C PD port rated at 65 watts, two USB-A QC ports at 30 watts apiece, and a micro-USB input (though you are best using the USB-C to recharge it).
We haven't seen it go on sale very often.

This travel kit from ESR works well if you want something that can prop your iPhone in portrait or landscape orientation. It can also display your Apple Watch
in Nightstand mode, so you can peek and see how long before you must get out of bed. The main body folds open with a MagSafe charging pad for your iPhone and a
slot behind for your AirPods. We have seen this dip a little lower, but this is still a solid deal.
</item 4>

<item 5>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
It fluctuates in price very often, but it's still a good deal.

Satechi's fold-up wireless charging stand has a 10,000-mAh capacity (complete with LEDs to show you how much juice you have left) and can wirelessly charge both
your phone and a wireless earbuds case (as long as it's Qi-certified). There's also a USB-C port to power up a third device. The only gripe we have is that it's
slow—delivering 10 watts of wireless charging power for phones (7.5 watts for iPhones), 5 watts for earbuds, and 10 watts via the USB-C port.

Apple 35-Watt Dual USB-C Port Compact Power Adapter Photograph: Apple

Apple's dual USB-C port power adapter is an essential accessory if you have a tendency to forget to pack chargers for your devices on the go. With two USB-C
ports, you can use it to recharge both your iPhone and MacBook simultaneously.
</item 5>

<item 6>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
What Are Invite-Only Deals?

During Prime Day this past summer, Amazon introduced invite-only deals—a system to help make it easier for Prime members to access deals that are expected to
sell out quickly—and the company brought it back for Prime Big Deal Days. The feature is only available on select products but it has spread across a variety of
categories and price points.

If a specific product is part of the Invite-Only Deals system, you'll see a “Request Invite” button on the right-hand side. All you have to do is click it for a
chance to buy the product at that sale price. However, it's important to note that there's no guarantee you'll receive the invite. You can learn more about the
program and how it works in our story on How to Shop Like a Pro During Amazon Prime Day.

When is Prime Day (Prime Big Deal Days)?

The second and presumably final Amazon Prime Day 2023 is happening right about.... now. Prime Day deals started flowing at 3 am EST on October 10 and will
continue through October 11.
</item 6>

<item 7>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
This means we can list items for sale on Amazon.com more quickly, benefiting both sellers and customers. When orders are placed, Sequoia also reduces the time
it takes to process an order through a fulfillment center by up to 25%, which improves our shipping predictability and increases the number of goods we can
offer for Same-Day or Next-Day shipping. Obviously this is all a matter of reducing delivery times — also the driving factor in the company’s Prime Air
investments. The company has already set next- and same-day delivery expectations in many areas, so one wonders when we arrive at the point where any additional
time savings becomes effectively negligible. I suspect if you were to put the question to Amazon, they would say “never.”

I didn’t get to that specific question during my time with Amazon Robotics chief technologist, Tye Brady. Instead, our conversation primarily focused on three
important (I think) topics. The first is the company’s pilots with Agility’s Digit systems.
</item 7>

<item 8>
14 Best Deals: TVs, Keyboards, Mice, Chargers, and Earbuds (Wired, 2023-10-19T15:56:15+00:00)
It's light, comfortable for a wide variety of hand sizes and shapes, and features a couple of extra buttons without becoming cluttered. It is designed with
esports professionals in mind, meaning it has nice, clicky buttons, hyper-fast response time, and solid wireless connectivity even around 10 feet away from the
receiver.

This gaming mouse has a comfortable chassis; extra thumb buttons; and, perhaps most importantly, a modest price. Even when it's not on sale, it's one of our
more affordable picks, and this deal just makes it even more accessible.

Other Tech Deals

Anker Prime Photograph: Anker

Anker is kicking off its Black Friday sale early with discounts and a buy-one-get-another-50-percent-off promotion. Make sure you use the listed code to snag
the discounted price for each product. We generally like most Anker gear, but standouts include the Anker Prime power bank and the Anker Nano Power Bank.
Anker's tiny 511 30-watt charger is also excellent.
</item 8>

<item 9>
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
</item 9>

<item 10>
Some of our favorite devices are on sale for Black Friday. (The Verge, 2023-11-24T15:42:21+00:00)
Older buildings especially suffer from what I can only describe as loose socket syndrome, where those very convenient modern boxy socket extenders with five
different USB and USB-C charging ports simply cannot stay in place and fall right out of the wall because they’re too heavy. After one (totally pleasant)
vacation where I had to charge my phone, watch, AirPods, and laptop in a weird corner of my room with the plug-in charging hub propped up on a strategically
balanced mountain of books and sham pillows, I bought this Anker combination extension cord / power strip. It’s not a full power strip — just a cube with a few
sockets along with USB and USB-C charging ports at the end of a five-foot cable. I’ve brought it on a few trips since then. It takes up extra space in my
suitcase but each time has left me feeling vindicated about the purchase.

The three prongs at the end of the cable are static, rather than folding flat for easy packing.
</item 10>

<item 11>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
It clicks right into the bottom of your device, and even comes in fun colors. This model has a 12-watt Lightning connector but there is a 22.5-watt USB-C
version for the iPhone 15 or Android phones for $22 ($10 off). Both connectors fold away when you aren't using them. If you use a particularly thick case, this
may not work. You'll likely be able to charge most phones fully once before needing to recharge the power bank itself via the included USB-C cable.

We are big fans of the Backbone One (8/10, WIRED recommends) and it appears in our Best Mobile Game Controllers guide. It slides open to cradle your phone and
is very responsive, with buttons and bumpers that feel nice and clicky. The USB-C version that is on sale will work with most Android phones and the new iPhone
15 range.

This 2-in-1 charger is featured in our guide to the Best MagSafe Accessories. The price matches the lowest we have tracked.
</item 11>

<item 12>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
The performance is fast, the recharging is fast. It even looks fast. It has a bright, 120-Hz AMOLED screen, great speakers, and surprisingly good battery life
for all that. Our main gripe is the IP64 water- and dust-resistance rating, which is not nearly as good as other flagship phones.

Ugreen's charger is, as the name suggests, a 145-watt charger with a 25,000-mAh battery. It's surprisingly compact for the power it provides, although at 1.1
pounds, it's definitely not ultralight. There are two USB-C ports and one USB-A port. What sets the Ugreen apart is that you can actually draw 145 watts while
charging. That works out to one USB-C port at 100W and the other at 45W. Very few other batteries we've tested are capable of that feat.

Photograph: Anker

The Anker Nano is one of our favorite portable power banks, particularly for phones.
</item 12>

<item 13>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
We have seen this dip a little lower, but this is still a solid deal.

The unusual design of Satechi's fold-up wireless charging stand allows it to charge both phones and a wireless earbuds case (if it supports Qi wireless
charging), plus a USB-C port to plug in a third device—not bad for a device that fits in your bag. It has a 10,000-mAh capacity with LEDs to show how much juice
is left. The downside is that it is slow, offering up to 10 watts of wireless charging power for phones (7.5 watts for iPhones), 5 watts for earbuds, and 10
watts from the USB-C port.

Best Prime Day Headphone Deals

Photograph: Sony

While its predecessor was one of the best pairs of wireless earbuds around, the WF-1000XM5 (7/10, WIRED Recommends) is still no slouch. They produce balanced
sound, are comfortable to wear, and have active noise cancellation.
</item 13>

<item 14>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
This 2.5-inch cube from Anker is a great compact charger. It comes with a MagSafe pad on top (that charges at up to 15 watts), a top section that hinges to a
60-degree angle to reveal a charging surface for your AirPods, and a shelf on the side that has a built-in Apple Watch charger (which can comfortably
accommodate any Apple Watch including the Ultra). You'll also get a 5-foot cable and a 30-watt charger in the box. It supports fast charging too.

Anker 737 Power Bank Photograph: Anker

We just added this power bank as our top upgrade pick in our guide to the Best Portable Chargers. It's pricey, but today's deal makes it more accessible. It
charges from zero to completely full in an hour and boasts a whopping 24,000-mAh capacity. And it's powerful enough to charge laptops and tablets as well as
phones and other gadgets. There's even a built-in display to monitor stats like temperature and remaining battery percentage.
</item 14>

<item 15>
54 Best Apple Black Friday Deals (2023): iPad, Apple Watch, AirPods (Wired, 2023-11-25T00:00:29+00:00)
You can just take it off to wirelessly charge your device.

This cable can do it all, which is why it's currently sitting at the top of our Best USB-C Cables guide. It can deliver 100 watts, transfer data at up to 40
Gbps, and serve an 8K display (or two 4K displays). It supports DisplayPort Alt Mode (DP Alt Mode), USB Power Delivery (USB-PD), and PPS, and it is
backward-compatible with all earlier standards. It's pricey, even with the discount, but it rarely dips this low. This is also the longest size; the shorter one
is also on sale.

The Creator Kit acts as the link between your phone and various mounting solutions. It comes with a magnetic locking mount that works with the Peak Design
SlimLink phone case and a few different mounting options including a Peak Design Arca quick-release plate, a GoPro mount adapter, and a 1/4-inch tripod mount.
</item 15>

<item 16>
The best Black Friday deals you can get for under $25 (The Verge, 2023-11-23T17:58:09+00:00)
The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can also use it to power up
smartphones, tablets, and other gadgets.

for $7.99 ($12 off) at Amazon. The lengthy USB-C cable is capable of delivering 100 watts of power to beefy laptops like the 16-inch MacBook Pro, but you can
also use it to power up smartphones, tablets, and other gadgets. PopSockets is taking 25 percent off various grips, mounts, cases, and other accessories,
including this PopGrip for MagSafe phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer.

phone handle / stand (on sale for $22.50) which is compatible with iPhone 12 phones and newer. The worst thing about AirTags is you need something to stick them
in. Here’s a pack of four AirTag keychain holders for $8.91.
</item 16>

<item 17>
Amazon’s Tye Brady discusses generative AI, humanoid robots and mobile manipulation (TechCrunch, 2023-10-28T13:04:25+00:00)
Amazon has worked with local and national governing bodies to ensure the same day delivery service complies. In a lot of ways, this is a bit of a brave new
world, and there are bound to be some stumbles on the way to a potential future where delivery drones from companies like Amazon and Alphabet’s Wing are a
common sight in the skies above our heads.

One thing Amazon has going for it on the pharmacy front is the fact that it doesn’t trade in narcotics, meaning that opioids won’t be flying over anyone’s
heads. Also, the company is going to start rolling out the new MK30 drone, which it claims is significantly quieter than the last model. Again, this is an
important thing if we’re planning to have these things buzzing around the skies.

Also worth pointing out is the arrival of the brand-new first-party system, Sequoia. The company notes:

Sequoia allows us to identify and store inventory we receive at our fulfillment centers up to 75% faster than we can today.
</item 17>

<item 18>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
Hands on with the Pixel 8 Pro: Darrell took the newly unveiled Pixel 8 Pro for a whirl, and he liked what he saw. While very similar to last year’s model (the
Pixel 7 Pro), Darrell felt that the improved cameras, brighter screen and enhanced AI-powered features made it enough of an upgrade to (potentially) warrant a
purchase — minus the underutilized temperature sensor. Stay tuned for his full review.

Turmoil at Flexport: Dave Clark, the former Amazon executive who was ousted as CEO of Flexport just a year into the job, fired back at its founder and board,
calling recent reporting on the logistics company “deeply concerning.” Clark made the comments Monday in a lengthy post on social media site X following a
report from CNBC that provided new information about his last days at Flexport, a freight forwarding and customs brokerage startup valued at $8 billion.
</item 18>

<item 19>
78 Absolute Best October Prime Day Deals (2023) (Wired, 2023-10-10T14:23:00+00:00)
Whenever you come back to your workstation with your MacBook, all you have to do is plug it in and you instantly have a multi-monitor setup. With an output of
up to 60 watts, you can use the dock to charge your laptop too.

Claiming the top spot in our Best USB Flash Drives guide, the SanDisk Extreme Pro balances speed, reliability, and price. The sleek aluminum case has a loop for
attaching it to a keyring and a slider to push out the USB-A plug. It is fast, performs reliably (we've been using one regularly for two years), and comes with
a lifetime warranty.

Best Prime Day Tablet Deals

Photograph: OnePlus

The OnePlus Pad (8/10, WIRED Recommends) is one of the few Android tablets we think is a worthy iPad alternative. It offers good performance, has great battery
life, and an excellent 144-Hz, 11.6-inch LCD display.
</item 19>

<item 20>
41 Best Prime Day Apple Deals (2023) (Wired, 2023-10-10T22:58:00+00:00)
This is also the lowest price we've tracked, yet.

If you're constantly working on the go, a portable monitor is a great way to get more screen real estate. This one from Mobile Pixels attaches to your laptop
screen using magnets (you'll have to be comfortable with sticking and leaving adhesive magnets on the back of your laptop) and connects via a USB-C cable.
Simply slide it out to reveal a 13-inch display. It adds some bulk and thickness to your laptop, but you can remove it when it's not in use.

We love this laptop stand for those who prefer working from your bed or couch. The stand's height isn't adjustable, but you have the option to raise the base to
position it at the best angle for typing, watching a movie on a tablet, or sketching. There's also extra space for your coffee mug and a small drawer for
storing knickknacks.

Twelve South StayGo Mini USB-C Hub Photograph: Twelve South

We've used this hub with iPads, but it's also great for MacBooks.
</item 20>
=== END ITEM id=cfe375bd8e7d2cae ===
