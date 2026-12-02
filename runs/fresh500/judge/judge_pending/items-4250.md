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

=== ITEM id=2ae4717132819d21 ===
Gold sentences and facts:
Sentence 0: Instead it’s Shai Hope, who is happily playing the anchor role, who faces five of the six deliveries.
  Fact 0.0: Shai Hope is happily playing the anchor role.
  Fact 0.1: Shai Hope faces five of the six deliveries.
Sentence 1: 6d ago 22.54 GMT 16th over: West Indies 112-4 (Hope 29, Powell 8) Hope, who is playing an exemplary innings, opens the face to steer Rehan for his first boundary.
  Fact 1.0: A commentary entry was posted 6 days ago at 22:54 GMT.
  Fact 1.1: The entry is for the 16th over.
  Fact 1.2: West Indies were 112-4 in the 16th over.
  Fact 1.3: Hope had 29 and Powell had 8 at that point.
  Fact 1.4: Hope is playing an exemplary innings.
  Fact 1.5: Hope opens the face to steer Rehan for his first boundary.
Sentence 2: 13 Dec 2023 00.58 GMT 12th over: West Indies 102-4 (Hope 26, Hetmyer 1) Just a single and the wicket off the over, Shai Hope can’t break the legspin shackles.
  Fact 2.0: A commentary entry is dated 13 Dec 2023 at 00:58 GMT.
  Fact 2.1: The entry is for the 12th over.
  Fact 2.2: West Indies were 102-4 in the 12th over.
  Fact 2.3: Hope had 26 and Hetmyer had 1 at that point.
  Fact 2.4: The over had just a single and the wicket.
  Fact 2.5: Shai Hope cannot break the legspin shackles.

Retrieved items:
<item 1>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Photograph: Randy Brooks/AFP/Getty Images King traipses off the pitch. Photograph: Randy Brooks/AFP/Getty Images

Updated at 22.14 GMT

6d ago 21.54 GMT 2nd over: West Indies 20-0 (King 3, Charles 13) Johnson Charles was playher of the match when West Indies beat England at the T20 World Cup 11
years ago. Charles walloped 84 off 56 balls that day, and he looks like he fancies something similar here. He pulls Woakes for a big six, albeit with a hint of
top-edge, and glides a boundary past short third man. West Indies are off to a flyer.
</item 1>

<item 2>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
Russell at his best adds so much to West Indies's side. With him at 7, and Holder, Shepherd and Hosein to follow, West Indies bat incredibly deep — Tim Wigmore
(@timwig) December 12, 2023

Updated at 23.48 GMT

12 Dec 2023 23.46 GMT England all out 171! Tymal Mills gets a gossamer thin edge through to Pooran and England are all out with three deliveries to spare! What
a turnaround for West Indies who were staring down the barrel with England flying 77-0 after six overs.



12 Dec 2023 23.44 GMT WICKET! Rashid b Joseph 0 (England 170-9) Rashid goes to swipe Joseph in the final over and hacks the ball onto his timbers. England nine
down…
</item 2>

<item 3>
West Indies clinch T20 series after Shai Hope edges hosts past England total (The Guardian, 2023-12-21T23:45:58+00:00)
after newsletter promotion

Quick Guide How do I sign up for sport breaking news alerts? Show Download the Guardian app from the iOS App Store on iPhone or the Google Play store on Android
by searching for 'The Guardian'.

If you already have the Guardian app, make sure you’re on the most recent version.

In the Guardian app, tap the Menu button at the bottom right, then go to Settings (the gear icon), then Notifications.

Turn on sport notifications. Was this helpful? Thank you for your feedback.

Halfway through their innings they were 62 for three, and if England had 15 more runs at the same point they had also made a complete hash of the rest of it.
That was a trap which, thanks to Hope’s 43-ball 43 as he again steered his side to their target, West Indies avoided. This batting display may have lacked their
usual flamboyance but until the final ball it was entirely appropriate for the occasion.

Amid the wider theme of transformation Adil Rashid’s excellence remains constant.
</item 3>

<item 4>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 00.03 GMT 2nd over: West Indies 30-0 (King 21, Mayers 9) Will Jacks to bowl his workmanlike spin at the other end. Uh-Oh! He drops short and Kyle
Mayers murders it, the ball lands on the roof of the stadium. That deserved everything it got. Mayers cuts for three behind point and then King skips jauntily
out of his crease to skim the ball for four down the ground!



12 Dec 2023 23.59 GMT 1st over: West Indies 16-0 (King 16, Mayers) Brandon King gets the home side off to a blistering start, sending Sam Curran down the ground
for four and swiping a brace of SIXES over mid-wicket. Game on!



12 Dec 2023 23.56 GMT No sooner have I sploshed some water on me teabag… the players emerge. West Indies need 172 to win!
</item 4>

<item 5>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 02.36 GMT James Wallace That’s it from me this evening/morning. Time to haul myself out of the OBO armchair and skulk off for some kip. That was an
intriguing game and sets up this T20I series nicely. A real statement has been laid down by Rovman Powell and his men, West Indies were up against it early
doors with England crunching their way to 112-2 off the first ten overs but Jos Buttler’s side only managed to make 59 runs off the next ten, losing eight
wickets along the way. A total of 171 was thirty or more shy of where England would have liked to have ended up and so it proved as West Indies peeled up their
sleeves and showed how muscular their own batting card is – the home side cleared the ropes fourteen times compared to England’s six. Andre Russell and Rovman
Powell found the stands with ease at the business end of the match to get West Indies over the line with eleven balls remaining.
</item 5>

<item 6>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
That’s Rashid’s 99th T20I wicket – in truth it was a bit of a drag down but from the front of the hand so it skidded onto Mayers who didn’t time it and was
caught by Brook in the deep. England needed that BIG TIME. A masterclass from Rashid in the rest of the over, Nicholas Pooran is the new man and his clip for
one is the only run from the over. 8th over: West Indies 79-2 (Hope 19, Pooran 1)

Updated at 00.56 GMT

13 Dec 2023 00.28 GMT 7th over: West Indies 78-1 (Mayers 35, Hope 19) Rehan to Kyle Mayers. First ball is dragged down and launched over the midwicket boundary
for SIX. Pressure on the young leggie. What a shot! Mayers holds the pose as he lofts a supreme drive down the ground for SIX more. Brutal elegance.
</item 6>

<item 7>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
Brutal elegance. Rehan comes back well with two sharply turning leggies. Bosh! Shai Hope gets in on the act and smears a length ball over mid on for the third
six of the over. It’s a learning curve for the tyro spinner but that doesn’t make it any less bruising.



13 Dec 2023 00.23 GMT 6th over: West Indies 59-1 (Mayers 22, Hope 13) Curran is called back, Mills granted just the one over for the time being. Two slower
balls bring two soothing dots for England. A single each to Mayers and Hope. Curran does very well to get out of the over with just three runs conceded.
Powerplay complete. How long till we see some spin from Rehan? Not long at all, he’s on for the next over.
</item 7>

<item 8>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
It would have been four but for an outstanding stop from Rehan Ahmed.



6d ago 23.12 GMT 19th over; West Indies 124-6 (Hope 37, Holder 1) Holder is almost run out first ball! He took a very dodgy single to mid-off and was well short
of the crease when Curran just failed to gather Rashid’s throw. Nine to win from six balls, Chris Woakes to bowl them.



6d ago 23.10 GMT WICKET! West Indies 123-6 (Russell c Livingstone b Curran 3) Oh my. Russell slugs a low full toss straight down the throat of Livingstone at
long-on, and England – who have been behind the game throughout this innings – are again dreaming of an improbable victory. West Indies need 10 from 7 balls.
</item 8>

<item 9>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 00.37 GMT 9th over: West Indies 87-2 (Hope 23, Pooran 3) Will the wickets slow the Windies as they did England? Rehan is replaced by Tymal Mills who
starts with another wide. Rusty stuff so far from the southpaw seamer. That’s better – a series of slower balls and back of the hand trickery restricts Pooran
and Hope before the final ball is top edged over Buttler’s head for a one bounce four. West Indies need 85 from 66 balls.



13 Dec 2023 00.32 GMT WICKET! Kyle Mayers c Brook b Rashid 35 (West Indies 79-3) The sorcerer follows his apprentice and bags a wicket first ball!
</item 9>

<item 10>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
In the episode, ‘ecky thump’ is a secret Lancastrian martial art using black puddings as a weapon. I’m not suggesting we go as far introducing black puddings
immediately. A phased withdrawal of the cricket bat will cause less fuss.” But what would you call The Hundred? Bloody Eck?

Updated at 22.00 GMT

6d ago 21.54 GMT WICKET! West Indies 20-1 (King c Buttler b Topley 3) One down, nine to go. Brandon King slogs Topley miles in the air towards mid-on, where
Buttler takes a simple catch. Jos Buttler takes the catch to dismiss Brandon King, and the first West Indies wicket is gone. Photograph: Randy Brooks/AFP/Getty
Images King traipses off the pitch.
</item 10>

<item 11>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Adil Rashid (right) celebrates the dismissal of Johnson Charles (left). Photograph: Randy Brooks/AFP/Getty Images

Updated at 22.43 GMT

6d ago 22.17 GMT 7th over: West Indies 51-2 (Charles 26, Hope 7) Rehan Ahmed’s first over disappears for 12. It started quite gently, with four singles and a
two off the first five balls, but then Charles clattered a no-nonsense straight six. “We’re not going to win this, Rob,” writes Guy Hornsby. “But I’m just here
to say I’m still watching for Woakes’ seam position and Rehan’s googly. That is all.”
</item 11>

<item 12>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 02.01 GMT 17th over: West Indies 157-6 (Powell 31, Russell 14) Tymal Mills is entrusted. Singles off the first two balls. Powell swipes a full ball
into the deep to collect a couple. SIX! Mills goes short and Powell gets a mighty top edge for a maximum! Fortune favours the brave, the Windies skipper gave
that everything and it could have gone anywhere. Mills sends one down the leg side – wide ball. Pressure on the bowler here… Shot! Short and wide from Mills and
sent to the fence with Swiss clock timing by Powell. Sixteen off the over, looking terminal for Buttler and co. 15 needed from 18 balls.
</item 12>

<item 13>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.50 GMT 15th over: West Indies 99-4 (Hope 23, Powell 1) Rashid finishes with figures of 4-0-21-2. He’s had a great series: eight wickets at 15 with an
absurd economy rate of 6.26. But he’s going to end on the losing side.



6d ago 22.48 GMT WICKET! West Indies 95-4 (Rutherford c Curran b Rashid 30) Buttler brings back Rashid for his final over, knowing it’s now or never for
England, and gets an immediate reward. Rutherford smashes a drive towards short extra, where Curran dives to his left to take a superb catch. It’s not the
despair, Laura…
</item 13>

<item 14>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
Hetmyer danced out of his crease and got a good piece of the length ball but it flew flat and hard to Duckett on the midwicket sponge. And he does it on his
100th T20I appearance! 💯#BBCCricket #WIvENG pic.twitter.com/LYhUBtNnUj — Test Match Special (@bbctms) December 13, 2023

Updated at 01.02 GMT

13 Dec 2023 00.49 GMT WICKET! Pooran c & b Rehan Ahmed 13 (West Indies 100-3) Rehan back into the attack after his first over was minced for n n n n nineteen.
Got him! Pooran flicks back a full ball and Rehan takes a nifty catch tumbling away to his left. Shimron Hetymer is the new batter and he tucks a single into
the leg side to open his account.
</item 14>

<item 15>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
Nicholas Pooran looks glum as his bails go flying. Photograph: Ricardo Mazalán/AP

Updated at 22.15 GMT

6d ago 21.59 GMT 3rd over: West Indies 30-1 (Charles 13, Pooran 9) Nicholas Pooran strolls to the crease and launches his second ball over midwicket for six.
And why not. England thought he had edged the next ball to the keeper, though eventually they ran out of time to review. West Indies need 103 from 17 overs.
“Evening Rob,” says Kim Thonger. “Jolly exciting this game, in a damaged sort of way. It occurs to me perhaps T20 internationals need a complete rebrand. May I
propose we rename them Ecky Thump. The term was Introduced in Kung Fu Kapers, a 1975 episode of BBC comedy The Goodies.
</item 15>

<item 16>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
6d ago 22.05 GMT 4th over: West Indies 34-2 (Charles 15, Hope 1) England needed early wickets to have a realistic chance of victory. One more in the Powerplay,
before they bring on Adil Rashid, would put them right back in the game.



6d ago 22.03 GMT WICKET! West Indies 33-2 (Pooran b Woakes 10) UltraEdge shows Pooran did edge that ball from Topley – but it doesn’t matter because Woakes has
got him! Pooran tried to ride the bounce of an awkward delivery that cramped him for room, took the inside of an angled bat and ricocheted onto the stumps.
Nicholas Pooran looks glum as his bails go flying.
</item 16>

<item 17>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
The wicket has given Ahmed a confidence boost and he gets out of the over with three dots. 11th over: West Indies 101-3 (Hope 25, Hetmyer 1)



13 Dec 2023 00.43 GMT 10th over: West Indies 99-2 (Hope 25, Pooran 13) Rashid is given another after his excellent first over. The googly is spotted by Pooran
and driven down the ground handsomely for SIX! A glide behind point bring a single, Hope returns the favour with a flick into the leg side. A short ball is
panned into the deep by Pooran for a couple to end the over. Bon Jovi O’clock – West Indies need 73 from 60. Time for a quick slurp for the players and a
knuckle stretch for me. Is there anybody alive out there?!
</item 17>

<item 18>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
We’ll be back to cover the second match in Grenada on Thursday, do join us for that. Until then, thank you and goodnight.

Updated at 02.36 GMT

13 Dec 2023 02.28 GMT Andre Russell is Player of the Match: In his first T20I in over two years he took 3-29 and smashed 29* off just 14 deliveries with the
game in the balance. He seems very pleased to be back in maroon. Life is so funny. Since when I got selected for the West Indies two weeks ago I’ve been
dreaming of being man of the match.”
</item 18>

<item 19>
West Indies v England: fifth and deciding men’s T20 cricket international – live (The Guardian, 2023-12-21T19:39:01+00:00)
West Indies are off to a flyer.



6d ago 21.49 GMT 1st over: West Indies 7-0 (King 1, Charles 2) There’s some early inswing to the right-handers for Reece Topley. Brandon King survives an LBW
appeal first ball – it was missing leg – before another inswinger to Johnson Charles runs away for four leg-byes. Every boundary hurts when the target is so
low, even in the first over.



6d ago 21.45 GMT After a very short break, the players are back on the field.
</item 19>

<item 20>
West Indies v England: first T20 international – live (The Guardian, 2023-12-12T21:49:56+00:00)
13 Dec 2023 00.20 GMT 5th over: West Indies 56-1 (Mayers 20, Hope 12) Woakes continues, after five balls he’s gone for just three runs. Can he get out of the
over cheaply? No – A length ball is clubbed down the ground for SIX with a minimum of fuss by Shai Hope. West Indies have come out of the traps as well as
England did, one over of the Powerplay left.
</item 20>
=== END ITEM id=2ae4717132819d21 ===

=== ITEM id=f53ec62f1d617d98 ===
Gold sentences and facts:
Sentence 0: Alternatively, you could buy a gift card to a store like GameStop (Amazon, GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.
  Fact 0.0: Buying a gift card to a store like GameStop is an alternative gift option.
  Fact 0.1: A GameStop gift card can be bought on Amazon.
  Fact 0.2: A GameStop gift card can be bought at GameStop.
  Fact 0.3: A store gift card is useful if the giver does not know which console the giftee prefers.
  Fact 0.4: A store gift card lets the giftee choose accessories and games.
Sentence 1: Luckily, we’ve got six recommendations, ranging from modern Nintendo classics (that you can’t play on any non-Nintendo console) to indie games that are perfect for the Switch.
  Fact 1.0: The authors have six recommendations.
  Fact 1.1: The recommendations range from modern Nintendo classics.
  Fact 1.2: The modern Nintendo classics cannot be played on any non-Nintendo console.
  Fact 1.3: The recommendations also include indie games that are perfect for the Switch.

Retrieved items:
<item 1>
The best portable chargers for your gear (Polygon, 2023-11-17T13:10:12+00:00)
If you buy something from a Polygon link, Vox Media may earn a commission. See our ethics statement .

Your time — and money — is precious. Polygon’s What to Buy has rounded up the best in gaming hardware, entertainment, tabletop, merch, and toys, and how to get
them for the best value, so you spend less time shopping and more time enjoying.

A power bank, also commonly referred to as a portable charger, is an essential purchase for anyone who’s on the go with a phone, tablet, or a gaming handheld
like a Nintendo Switch or a Steam Deck. It lets you recharge your precious gadgets one or more times via a USB connection, so you can keep talking, texting, or
gaming throughout the day.

Power banks range in price depending on a few factors: how compact it is, what kind of ports it has, how much battery capacity it contains (typically measured
in mAh), and how quickly it can recharge your devices.
</item 1>

<item 2>
Polygon’s Dec. 9, 2023 roundup highlights weekend gaming deals: Amazon sells $50 Xbox gift cards for $45; Target cuts three-month Game Pass Ultimate
subscriptions from $49.99 to $44.99, including access to games such as Hi-Fi Rush, Cocoon, Venba, and Starfield. Woot offers the 8BitDo Xbox Arcade Stick for
$74.99, down from $119.99—a best-ever price for fighting-game fans.
</item 2>

<item 3>
The best video games of the year so far (Polygon, 2023-10-31T16:30:45+00:00)
For the first year in recent memory, scale did not necessitate tradition, and scope did not preclude getting weird. In 2023, nothing was sacred in video games,
and so they felt more vibrant than ever.

Sure, some of the more “focused” games threw us for a pleasant loop: Dredge begins as a lonely fishing sim before transforming into something otherworldly, and
Humanity morphed from a pensive art project into an all-out war. Dave the Diver, similarly, is not so much about being a diver as it is about running a sushi
restaurant, or hunting for alien artifacts, or conversing with said aliens, or — you get the point. Whether you booted up your Steam Deck for a cross-country
flight or hid your Switch off screen during that boring Zoom meeting, the game you returned to was rarely the one you left behind.

This amorphousness (I’m begging our copy editor to let this one slide, because what other “word” could adequately summarize the video games of 2023?)
</item 3>

<item 4>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Price: $119.99 Amazon Best Buy

8BitDo SN30 Pro (Special Edition) The 8BitDo SN30 is more than a small controller best suited for tiny hands. It also oozes nostalgic vibes to make you feel a
bit of what mom and dad did while playing the original SNES — albeit, with modern games on PC or the Nintendo Switch. What’s more, its see-through color schemes
are sure to entice just about everyone, regardless of what year you were born.

Price: $44.99+ Amazon Walmart 8BitDo

Nintendo Switch Lite (Isabelle’s Aloha Edition) The Steam Deck may have ushered in a new era of handheld gaming, but it’s a bit pricey and overbearing for a
child. That said, there’s still no substitute for the simplicity of Nintendo’s Switch Lite and its travel-friendly 5.5-inch display.
</item 4>

<item 5>
Polygon’s 2023 guide recommends 35 Nintendo Switch games for local multiplayer, from two-player adventures and puzzles to larger party games. Picks span farming
(Stardew Valley), chaotic teamwork (Untitled Goose Game, Overcooked), platformers (Super Mario Bros. Wonder, Cuphead), RPGs, roguelikes, sports, racing, and
escape rooms. The list highlights couch play for cooperation, friendly competition, and shared mayhem; some games offer limited co-op modes.
</item 5>

<item 6>
Polygon recommends six Switch games for new owners: **Breath of the Wild**, an accessible open-world Zelda built around exploration; **Animal Crossing: New
Horizons**, a real-time island-life and design game with visiting friends; and **Super Mario Odyssey**, expansive, whimsical platforming with Cappy
transformations and collectibles. For portable indie play, try **Hades**, a story-rich roguelite with mix-and-match powers; **Stardew Valley**, farming,
friendships, and co-op
</item 6>

<item 7>
The 35 best couch co-op games for Nintendo Switch (Polygon, 2023-10-20T16:20:53+00:00)
Many games are huge. Others are endless. Some are so exciting that they swallow our news feeds whole. That’s where Polygon’s What to Play comes in: We curate
the best, most innovative, and most intriguing games on every platform, so you can spend less time searching, and more time playing.

There’s a lot to love about the Nintendo Switch, not least of which is the abundance of titles with local multiplayer features, making it a great console for
game night with friends or a casual play session with a roommate. We’ve collected some of our favorite titles that allow for good old-fashioned local play.

It’s also my preferred play style, as the last few years have given me more excuses to stay in and try new games. Local multiplayer makes ass-kicking games much
more approachable, thanks to friends respawning my character. I also love building something together in real time, like a farm in Stardew Valley, or causing
communal chaos like with Untitled Goose Game’s treacherous honking.
</item 7>

<item 8>
Polygon’s 2023 top 50 was chosen through staff voting, advocacy, and debate. Eligible games were released, substantially updated, or newly culturally relevant
in 2023; the eligibility cutoff was Nov. 30. The article begins the list at No. 50 with *Mr. Sun’s Hatbox*, by Kenny Sun, available on Nintendo Switch and
Windows PC.
</item 8>

<item 9>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is currently available via gift card at Amazon and
Walmart for $71.89 ($8 off).

. In addition to offering all the same benefits as the Switch Online membership, it also grants access to Game Boy Advance, Sega Genesis, and Nintendo 64 games,
as well as DLC content for some titles. Individual plans cost $49.99 (Amazon, Walmart), while a family plan — which allows for up to eight accounts — is
currently available via gift card at Amazon and Walmart for $71.89 ($8 off). Alternatively, you could buy a gift card to a store like GameStop (Amazon,
GameStop), which is useful if you don’t know which console your giftee prefers or want to give them the option of buying accessories and games.

Gifts for the adventurers and globe-trotters

Is your giftee in dire need of a screen break?
</item 9>

<item 10>
Save on the winners from the 2023 Game Awards this weekend (Polygon, 2023-12-09T15:00:00+00:00)
We’re coming up for air from our coverage of The Game Awards to loop our readers in on some of the best deals happening this weekend. If you’re looking to
experience some of the winners from the 2023 Game Awards for yourself, you can find discounts on a variety of titles on Steam. Some other highlights you might
want to check out include a sitewide sale on Blu-Rays from The Criterion Collection, and the Xbox Series X matching its Black Friday price on Walmart and
Amazon.

As we do every weekend here at Polygon, we’ve rounded up a collection of our favorite deals from the worlds of gaming and entertainment, along with some of the
best-selling products that have made a recent appearance on our site.

The best gaming deals this week

Steam is discounting many contenders from the 2023 Game Awards and winners from the past nine years.
</item 10>

<item 11>
The best controllers for PC gaming (Polygon, 2023-11-17T13:15:48+00:00)
Your time — and money — is precious. Polygon’s What to Buy has rounded up the best in gaming hardware, entertainment, tabletop, merch, and toys, and how to get
them for the best value, so you spend less time shopping and more time enjoying.

Finding the best controller for playing PC games is a more personal journey than it sounds. It’s got to be comfortable to use, with every button, stick, and
trigger easily in reach. It’s also important that you’re getting the features you want. For example, those might include easy setup on PC, good battery life,
multi-platform compatibility, and accessibility options, like the ability to remap buttons and adjust stick or trigger sensitivity.

At Polygon, we play games on a lot of consoles and platforms — both new and old. Our staff has a wide variety of preferences and needs. We’ve come together to
share our favorite PC-ready controllers.

Microsoft Xbox controller

On the Polygon team, the Xbox controller got the highest number of endorsements of any controller.
</item 11>

<item 12>
Polygon’s 2023 guide frames portable chargers as useful for people carrying phones, tablets, or gaming handhelds such as the Nintendo Switch and Steam Deck. USB
power banks can recharge devices one or more times, helping users stay connected or keep gaming while away from outlets. Prices vary based on size, ports,
battery capacity (measured in mAh), and charging speed. Vox Media may earn commissions from purchases through Polygon links.
</item 12>

<item 13>
The Verge’s October 2023 deal roundup featured games including Mario + Rabbids Sparks of Hope for $30, Mario Golf: Super Rush and Super Mario Maker 2 for $39.99
each, Metroid Dread for $40, and Cuphead for $28 with DLC. Xbox Series X was $400; Xbox storage cards started at $130, with a WD_Black 1TB card for $124.99.
Board-game deals included Catan ($27), Happy Salmon
</item 13>

<item 14>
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
</item 14>

<item 15>
The Verge’s 2023 holiday gift guide for kids (The Verge, 2023-12-18T23:14:07+00:00)
Poetry for Neanderthals Good game is good. Fun time be had by all. Me think you enjoy. That may sound like word crimes, but it’s the gist of playing Poetry for
Neanderthals. Up to six players are tasked with getting their team to guess a word or phrase using only single-syllable words. And if you don’t, be prepared to
get whacked with an inflatable club.

Price: $19.99 Amazon Walmart Target

Disney Illusion Island (Nintendo Switch) Disney Illusion Island is a terrific intro to 2D side-scrolling “Metroidvania”-style games for kids. The art style is
cute and fun, you can play with up to three others in co-op mode, and if anyone is ever struggling and gets dangerously low on health, you can give them an
in-game hug to restore their vitality.
</item 15>

<item 16>
The Verge’s guide offers 40-plus last-minute digital gifts available by Christmas Day, organized by interests: streaming (Disney Bundle, $14.99/month), gaming
(PlayStation Plus, Nintendo Switch Online), travel (GetYourGuide, Pack & Go, rideshare cards), wellness (Peloton, Headspace, Fitbit Premium), food (wine,
cooking classes, meal delivery), music (Apple Music, Tidal, Fender Play), books (Comixology, Book of the
</item 16>

<item 17>
The Verge’s 2023 kids’ gift guide spans games, toys, tech, creativity, reading, and family activities, with prices from about $9 to $250. Picks include Poetry
for Neanderthals, Disney Illusion Island, Magna-Tiles, Pokémon pajamas, custom face socks, art supplies, a buildable Lego-style mechanical keyboard, kid-safe
headphones, Kindle Kids, Switch devices, an iPad, Echo Dot Kids, Furby, bubble and Nerf blasters
</item 17>

<item 18>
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
</item 18>

<item 19>
Here are over 40 last-minute gifts you can still nab before Christmas (The Verge, 2023-12-24T19:15:58+00:00)
Nintendo Switch lovers, meanwhile, might enjoy an annual subscription to Nintendo Switch Online , which starts at $19.99 a year (Amazon, Best Buy, and
GameStop). The membership lets giftees play with more than 70 retro games released during the NES, SNES, and original Game Boy eras. They can also play online
with friends and access cloud saves.

, which starts at $19.99 a year (Amazon, Best Buy, and GameStop). The membership lets giftees play with more than 70 retro games released during the NES, SNES,
and original Game Boy eras. They can also play online with friends and access cloud saves. If you’re willing to fork out extra money, you can also buy an annual
Nintendo Switch Online + Expansion Pack subscription . In addition to offering all the same benefits as the Switch Online membership, it also grants access to
Game Boy Advance, Sega Genesis, and Nintendo 64 games, as well as DLC content for some titles.
</item 19>

<item 20>
6 games to play first on your new Nintendo Switch (Polygon, 2023-12-24T15:00:00+00:00)
Many games are huge. Others are endless. Some are so exciting that they swallow our news feeds whole. That’s where Polygon’s What to Play comes in: We curate
the best, most innovative, and most intriguing games on every platform, so you can spend less time searching, and more time playing.

eCongrats, you are the owner of a Nintendo Switch! It’s a wonderful position to be in, as the console has a robust, delightful library of games. Plus you not
only get to play them on a television screen or monitor; you can also take the console with you wherever you need to go. And it doesn’t hurt that there are tons
of cute Joy-Con colors, a great pro controller, and lots of themed peripherals for fans of all stripes.

The hardest part is where to even start, in terms of sorting through your options. Luckily, we’ve got six recommendations, ranging from modern Nintendo classics
(that you can’t play on any non-Nintendo console) to indie games that are perfect for the Switch.
</item 20>
=== END ITEM id=f53ec62f1d617d98 ===

=== ITEM id=db56475dfb73875d ===
Gold sentences and facts:
Sentence 0: Despite its huge popularity, the once undisputed queen of online retailers now faces stiff competition from abroad, challenging economic headwinds, and a maturing clientele potentially seeking a more tailored experience.
  Fact 0.0: The retailer has huge popularity.
  Fact 0.1: The once undisputed queen of online retailers now faces stiff competition from abroad.
  Fact 0.2: The once undisputed queen of online retailers faces challenging economic headwinds.
  Fact 0.3: The once undisputed queen of online retailers faces a maturing clientele potentially seeking a more tailored experience.
Sentence 1: “We can do a bit more marketing, we can hire the top people but we also have a much bigger equity cushion,” he said.
  Fact 1.0: The speaker said they can do a bit more marketing.
  Fact 1.1: The speaker said they can hire the top people.
  Fact 1.2: The speaker said they also have a much bigger equity cushion.

Retrieved items:
<item 1>
ASOS’s pre-tax losses surged to nearly £300m for the year to September 2023, from £31m, while net debt including leases reached £648.5m. Challenges include
economic pressures, weather-related stock cuts, costly free returns, and customers shifting to social commerce, brand websites and more curated shopping. ASOS
plans £30m more in marketing and a renewed fashion focus; a Topshop sale may raise cash. Competition includes Shein, which acquired Missguided. Despite
</item 1>

<item 2>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
Scalable Capital, a Munich startup that aims to make investing in financial markets accessible to a wider range of consumers, is putting more fuel in its tank
to drive deeper into Europe. The company has raised €60 million in equity ($65 million at today’s rates). It will be using the funds to build out its business
in the six countries — Germany, Austria, Italy, France, Spain and Netherlands — where it is already active and to expand into more. Balderton is leading the
round, with participation from HV Capital out of its new growth fund and other unnamed existing backers.

Contrary to the startup’s name, this round is coming in at a flat valuation of $1.4 billion. This was the same valuation Scalable Capital had the last time it
raised money — $180 million in 2021, a round led by Tencent, with BlackRock, HV and Tengelmann participating.
</item 2>

<item 3>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
In 2022, it was the most-googled fashion brand in the world and made a reported £18.9bn in revenue, suggesting that fast fashion is not falling out of favour
with consumers who want to find entire outfits on a budget.
</item 3>

<item 4>
Sam Altman backs teens’ startup, Google unveils the Pixel 8 and TikTok tests an ad-free tier (TechCrunch, 2023-10-07T20:15:26+00:00)
On Equity this week, the crew talked about the SBF trial; deals from VR firms Rainforest, At One Ventures, Section 32 and Greylock, where venture funding has
declined; and how Fearless Fund, a firm founded to invest in women of color, is being barred from awarding grants to Black women founders.

Meanwhile, Found featured Esther Rodriguez-Villegas from Acurable, a medical device company that makes patient-friendly wearable devices to diagnose and manage
respiratory conditions at home. As a career-long academic, Rodriguez-Villegas talks about how she never intended to be a founder until she learned about how the
currently available medical devices make it extremely difficult to detect and treat diseases like sleep apnea and epilepsy.

And over on Chain Reaction, Jacquelyn did a crossover episode with Alex about the SBF trial.
</item 4>

<item 5>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
“Once large online retailers get to a certain size, it can become laborious for customers to scour their whole catalogue,” Smith explains. “The online fashion
landscape is evolving now to a point that customers are looking for a more tailored service from websites.”

With the rise of shopping on social media, too, young people are increasingly buying individual items from retailers on Instagram and TikTok or instead shopping
directly from the brands that ASOS stocks, such as Pull and Bear, Stüssy and Bershka, which all have their own websites.

ASOS distribution centre near Barnsley, South Yorkshire. (PA)

“ASOS’s busy 20-something [target] market doesn’t necessarily have the time to sift through dozens of item pages,” adds Smith. “So curated collections and
recommendations based on user input may be one of the changes they eventually look at.”
</item 5>

<item 6>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
Stay ahead of the trend in fashion and beyond with our free weekly Lifestyle Edit newsletter Stay ahead of the trend in fashion and beyond with our free weekly
Lifestyle Edit newsletter Please enter a valid email address Please enter a valid email address SIGN UP I would like to be emailed about offers, events and
updates from The Independent. Read our privacy notice Thanks for signing up to the

Lifestyle Edit email {{ #verifyErrors }} {{ message }} {{ /verifyErrors }} {{ ^verifyErrors }} Something went wrong. Please try again later {{ /verifyErrors }}

We’ve all been there. A friend’s wedding is three days away and you don’t have anything to wear. The last thing you want to do is drag yourself around
high-street shops, so inevitably you turn to ASOS. After all, the company is known for its next day delivery and easy returns service.
</item 6>

<item 7>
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
</item 7>

<item 8>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
That is despite the fact that the startup is now “four or five times bigger” than it was two years ago, according to co-CEO Erik Podzuweit, who co-founded the
company with Florian Prucker.

Today, Scalable Capital, which started as a digital wealth management platform, now describes itself as a full-service brokerage. It has 1.2 million savings
plans on the platform, which it tells me works out to over 600,000 customers, and close to €17 billion under management, with products covering ETFs, stocks,
funds, bonds, cryptocurrencies and derivatives, and loans. It gives users access to investing in 8,000 stocks, 2,500 ETFs and 3,500 funds among other products;
ETFs are the most popular today.

That speaks a lot to the ongoing pressure on startups amid a very tight market for finance at the moment in the region. (More on that theme in the latest
annual, barometric report from Atomico.)
</item 8>

<item 9>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
Despite the profit slump and predicted future losses, José Antonio Ramos Calamonte, ASOS’s chief executive, said in the report that the company has made “good
progress” in “a very challenging environment” and would continue to invest in its brand and stock more fashionable lines of clothing.

The company plans to spend £30m more on marketing and said it was going “back to fashion” with its products “geared around fashion and excitement”.

As ASOS faces huge losses, it was reported this week that the Chinese-founded retailer Shein has acquired UK company Missguided, with plans to “reignite” the
online retailer that was only bought out of administration by Mike Ashley’s Frasers Group a year and a half ago.

Despite calls for boycotts from anti-fashion campaigners, Shein is currently valued at around £53bn, having expanded globally and bought many of its rival
brands.
</item 9>

<item 10>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
In July and August, the retailer said it was hit by wet during the summer months, forcing the retailer to cut its stock by 30 per cent.

Some experts now say that the holes within ASOS’s business model are becoming apparent. Rick Smith, Managing Director of business recovery firm Forbes Burton
tells The Independent that ASOS’s business model of allowing large numbers of free returns makes the company susceptible to financial losses during challenging
economic conditions.

“The buying culture within their target demographic sees several items returned for each order placed, which can make for slim profit margins,” Smith explains.
“ASOS has enjoyed a stratospheric rise since their inception, but have perhaps reached their ceiling now and need to cut their cloth accordingly, especially
given the amount of economic headwinds [such as as the cost of living crisis] in play at the moment.”

The buying habits of consumers have also shifted in the 23 years since ASOS launched. Smith says that sifting through hundreds of products has become a
painstaking and often unenjoyable task for its customers.
</item 10>

<item 11>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
“It’s leaner, obviously,” he said, likening it to how some e-commerce companies might invest in building out their own logistics, and some work with third
parties (Scalable’s banking partners, in lieu of a license, include ING). “Maybe I wouldn’t rule [getting a license] out forever. But right now we’re focusing
on building products and launching new markets and we are faster doing it our way.”

The other big forces that are playing in the market include the looming presence of AI and how it will be used both to manage investing platforms, but also
investments themselves; and the general state of the economy: Generally, markets have been in the doldrums, with inflation, and unfavorable interest rates
bringing a chilling effect to consumers’ inclination to take risks and invest money that could be used more immediately elsewhere.

Scalable’s positioning, as it is with others like it, is that it leaves the door open for smaller and more incremental buy-ins from its customers.
</item 11>

<item 12>
TechCrunch’s Oct. 13 newsletter says a survey of 50+ founders found no consensus on whether events pay off; value depends on circumstances. It also covers AI’s
risks and creative-economy debate, Meta Quest 3, Pixel 8, Sonos’s overturned $32.5M award, Reddit apps, creator platforms, and Google making passkeys the
default. Nov. 3 argues startups should tackle difficult, defensible problems. Early-stage high-growth firms may still raise
</item 12>

<item 13>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
“So curated collections and recommendations based on user input may be one of the changes they eventually look at.”

ASOS, which originally stood for As Seen On Screen, initially started trading with the tagline “Buy what you see on film and TV” as it exclusively sold
imitations of clothing worn by celebrities. That business model quickly expanded away from the world of replica products: ASOS now offers 850 affordable to
mid-range high-street brands and ships to 196 countries.

But the company is also now tackling a debt issue, with net debt including leases now at £648.5m, up from £533m the year before. Analysts predict that the
online fashion site may need to raise quick cash soon – potentially through the rumoured sale of its Topshop brand, which ASOS acquired when the Arcadia Group
went bust in 2021 and closed Topshop’s bricks and mortar stores.
</item 13>

<item 14>
WTF is going on at OpenAI? We have theories (TechCrunch, 2023-11-18T00:09:53+00:00)
2. Do they disagree on long-term strategy?

Despite being the hottest tech company in the world right now and everyone talking about ChatGPT, OpenAI isn’t exactly a sound business. It’s shoveling money
into the furnace as fast as it can by serving, by all accounts, a fantastically expensive product at bargain-bin prices.

That’s all well and good for a year or two, but at some point that strategy changes from a growth hack to an existential liability. Could Altman and the board
have had irreconcilable differences on where that point lies?

This doesn’t seem so likely. The company has been very deliberately pursuing this very publicly, confidently and on a long-term basis. Altman and the board seem
to be in sync on this, at least for the present.

3. Do the numbers not add up?

On the other hand, could OpenAI be losing even more money than Altman admitted or projected? It seems impossible, but the costs of running this operation have
no precedent, nor really does the operation itself.
</item 14>

<item 15>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
Late last month, Robinhood — the tech company best known for democratizing investing in the U.S. — finally took its first step into international (and European)
territories, opening an office in the U.K. (and just today launching crypto trading in the EU on the back of that). Other players out of the U.K. market with
clear European ambitions include Freetrade and Lightyear.

And just yesterday, Scalable Capital’s biggest rival among startups, Trade Republic, secured a full banking license from the European Central Bank. The latter,
backed by Sequoia among others and last valued at $5.3 billion back in June 2022 (via PitchBook), said it will use the new license to launch more savings and
investment products — a move that will lay the gauntlet down for Scalable to figure out if, and how, it will level up.

For now, Scalable Capital is holding steady and not pursuing a license itself, said Podzuweit.
</item 15>

<item 16>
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
</item 16>

<item 17>
Here’s how Rainforest, a budding Stripe rival, aims to win over software companies (TechCrunch, 2023-10-08T14:16:01+00:00)
account-to-account payment grows

Recapitalization, $60M Series D support growth of e-commerce financier Clearco

Stitch raises $25M Series A extension led by Ribbit Capital, increasing the round’s total to $46M

Resy and Eater co-founder raises $24M for Blackbird, a restaurant loyalty platform

Sparx wants to do for enterprise what Truebill did for consumer recurring bills

Ten Key Labs wants to simplify managing equity for startups

Seen elsewhere

Logistics company Loop raises $35M to modernize the supply chain (Also, check out TechCrunch’s previous story on Loop.)

Shift4 acquires SpotOn unit for $100M (TechCrunch previously covered SpotOn here.)

Reserv raises $20M for AI-driven insurtech software

Vyzer raises $6.3M seed round for AI-powered wealth management platform

Kafene adds another $12.6M to its Series B round (TechCrunch previously covered Kafene here.)
</item 17>

<item 18>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
(More on that theme in the latest annual, barometric report from Atomico.)

“Yes, we are four or five times bigger than we were at the last round,” Podzuweit said in an interview. “So like for like, obviously it’s a very attractive deal
for the investor. But in the current market environment, I think it’s really cool that we managed to get to pull this off.” He confirmed that the company still
has “the majority of the money from the last funding round” in the bank, but this extra injection means it can be a little more aggressive in its approach. “We
can do a bit more marketing, we can hire the top people but we also have a much bigger equity cushion,” he said. The company has now raised more than $345
million, it said.

Indeed, the fundraise may be coming at a tight time for startup finance, but one likely reason that Scalable took the money now is that, for neobrokers, the
landscape is getting more competitive and crowded.
</item 18>

<item 19>
Fast fashion retailer ASOS struggles to engage consumers as company losses balloon (The Independent - Life and Style, 2023-11-01T15:36:20+00:00)
After all, the company is known for its next day delivery and easy returns service.

Though many of us are reliant on the online fast fashion retailer for last-minute holiday purchases or big seasonal shops, a new report shows that ASOS’s
pre-tax losses ballooned to almost £300m in the year to 3 September, compared with £31m the previous year, according to the results published on Wednesday (1
November).

Despite its huge popularity, the once undisputed queen of online retailers now faces stiff competition from abroad, challenging economic headwinds, and a
maturing clientele potentially seeking a more tailored experience. Leading some to ask, is ASOS in SOS?

When ASOS was launched in 2000, the online retailer was considered revolutionary. It was like a supersize department store at your fingertips and became the
first online retailer that UK customers could visit and find hundreds of dresses for £30 all in one place.

But, in recent years, the company has been cutting its stock as it faces severe profit and revenue losses.
</item 19>

<item 20>
European neobroker Scalable Capital raises $65M on a flat $1.4B valuation (TechCrunch, 2023-12-07T07:29:44+00:00)
On top of this, Podzuweit points out that the startup’s average user age is 35, a person perhaps with more disposable income than some of the younger consumers
that other neobrokers have courted.

The focus on ramping up at a time when the market looks like it has cooled is also very much in line with the ethos of investing, where people often put down
their money at lower points if they believe that it will represent a great deal in the longer run. Of course, only time will tell whether that firm belief in
growth longer term will play out as hoped.

Balderton general partner Rana Yared is joining the board with this round. “Scalable’s one-stop, digital-first, wealth building and generating platform brings a
suite of top-class financial products to individuals across Europe, and is unparalleled in the market,” she said in a statement. “We’ve been impressed by Erik,
Florian and team’s vision and execution to date and are delighted to be supporting them in this next chapter.”
</item 20>
=== END ITEM id=db56475dfb73875d ===
