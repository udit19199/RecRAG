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

This file has 4 items.

=== ITEM id=01928fdddf09c2c8 ===
Gold sentences and facts:
Sentence 0: Songwriter ( s ) Kirsty MacColl / Philip Rambow
  Fact 0.0: The songwriters of the song are Kirsty MacColl and Philip Rambow.
Sentence 1: `` There 's a Guy Works Down the Chip Shop , Swears He 's Elvis '' Single by Kirsty MacColl from the album Desperate Character A-side `` There 's a Guy Works Down the Chip Shop Swears He 's Elvis '' B - side `` Hard To Believe There 's a Guy ... ( country version ) '' Released May 1981 Format 7 '' Vinyl Genre Country pop Label Polydor Songwriter ( s ) Kirsty MacColl / Philip Rambow Producer ( s ) Barry Farmer Kirsty MacColl singles chronology `` Keep Your Hands Off My Baby '' ( 1981 ) `` There 's a Guy Works Down the Chip Shop , Swears He 's Elvis '' ( 1981 ) `` See That Girl '' ( 1981 ) `` Keep Your Hands Off My Baby '' ( 1981 ) `` There 's a Guy Works Down the Chip Shop Swears He 's Elvis '' ( 1981 ) `` See That Girl '' ( 1981 )
  Fact 1.0: 'There's a Guy Works Down the Chip Shop, Swears He's Elvis' is a single by Kirsty MacColl.
  Fact 1.1: 'There's a Guy Works Down the Chip Shop, Swears He's Elvis' is from the album Desperate Character.
  Fact 1.2: The single's A-side is 'There's a Guy Works Down the Chip Shop Swears He's Elvis'.
  Fact 1.3: The single's B-side is 'Hard To Believe There's a Guy ... (country version)'.
  Fact 1.4: The single was released in May 1981.
  Fact 1.5: The single's format is 7-inch vinyl.
  Fact 1.6: The single's genre is country pop.
  Fact 1.7: The single's label is Polydor.
  Fact 1.8: The single's songwriters are Kirsty MacColl and Philip Rambow.
  Fact 1.9: The single's producer is Barry Farmer.
  Fact 1.10: The Kirsty MacColl singles chronology includes 'Keep Your Hands Off My Baby' (1981).
  Fact 1.11: The Kirsty MacColl singles chronology includes 'There's a Guy Works Down the Chip Shop, Swears He's Elvis' (1981).
  Fact 1.12: The Kirsty MacColl singles chronology includes 'See That Girl' (1981).
  Fact 1.13: The Kirsty MacColl singles chronology includes 'Keep Your Hands Off My Baby' (1981) a second time.
  Fact 1.14: The Kirsty MacColl singles chronology includes 'There's a Guy Works Down the Chip Shop Swears He's Elvis' (1981).
  Fact 1.15: The Kirsty MacColl singles chronology includes 'See That Girl' (1981) a second time.

Retrieved items:
<item 1>
Sgt. Pepper's Lonely Hearts Club Band
He explained : `` I was a hitter . I could n't express myself and I hit '' . In Womack 's opinion , the song encourages the listener to follow the speaker 's
example and `` alter their own angst - ridden ways '' : `` Man I was mean , but I 'm changing my scene and I 'm doing the best that I can . '' Jump up ^ The
backing track for `` Fixing a Hole '' was recorded at Regent Sound Studio , in west London , after EMI refused to cancel another band 's booking when the
Beatles wanted to schedule a last minute session at Abbey Road . Jump up ^ For the 17 March 1967 recording of `` She 's Leaving Home '' , McCartney hired Mike
Leander to arrange the string section as Martin was occupied producing one of his other artists , Cilla Black . Martin was upset to discover that Leander had
written the arrangement in his absence , but conducted the musicians using the score more or less as written . Jump up ^ Emerick first employed this method in
1966 , while creating the ambiance for `` Yellow Submarine '' from Revolver .
</item 1>

<item 2>
Lord Have Mercy on the Working Man
Critical reception ( edit ) Teresa M. Walker , in her review for the Gainesville Sun , said that with the assistance from superstars on the final chorus , the
song `` should shoot up the charts . '' Dave Larsen of the Dayton Daily News cited it as one of the stronger tracks on the album , saying that the album ``
works best when Tritt sticks with the populist approach . '' Alanna Nash of Entertainment Weekly said of the song , `` Tritt finds a solid image for his laborer
's lament ( ... ) But the melody is so slight that he resorts to an acoustic arrangement that evokes Jimmie Rodgers and the young Roy Acuff . '' Deborah Evans
Price , of Billboard magazine gave the song a mixed review , saying that while the final chorus of song features famous country artists , it was too bad that
the entire song is n't as strong as the last verse . Music video ( edit ) Jack Cole directed the song 's music video .
</item 2>

<item 3>
Bad Boys (Inner Circle song)
203 . ISBN 1 - 894663 - 96 - 9 . External links ( edit ) Lyrics of this song at MetroLyrics ( hide ) Inner Circle Ian Lewis Roger Lewis Bernard `` Touter ''
Harvey Michael Sterling Lancelot Hall Trevor `` Skatta '' Bonnick Michael `` Ibo '' Cooper Stephen `` Cat '' Coore William Stewart William `` Bunny Rugs ''
Clarke Irvin `` Carrot '' Jarrett Milton `` Prilly '' Hamilton Charles Farquharson Calvin McKenzie Funky Brown Jacob Miller Lester Adderley Norman Grant Rick
Hunt Calton Coffie Dave Gonzales Kris Bentley Jr . Jazz Albums Bad to the Bone ( 1992 ) Singles `` Bad Boys '' `` Sweat ( A La La La La Long ) '' `` Games
People Play '' Related Discography Retrieved from `` https://en.wikipedia.org/w/index.
</item 3>

<item 4>
Lord Have Mercy on the Working Man
It was released in August 1992 as the first of five singles from his third studio album , T-R-O-U-B-L-E . The song became Tritt 's tenth entry on the Billboard
Hot Country Singles & Tracks ( now Hot Country Songs ) charts , where it peaked at number 5 . Contents ( hide ) 1 Content 2 Critical reception 3 Music video 4
Chart performance 5 References 6 External links Content ( edit ) `` Lord Have Mercy on the Working Man '' is a moderate up - tempo whose lyrics centralize on a
theme of economic injustice towards blue collar workers . The instrumentation features various forms of percussion from Sam Bacco , including crotales , wobble
board , spoons and a broom . Richard Bennett and Wendell Cox play guitar solos before the third verse , and Brooks & Dunn , T. Graham Brown , George Jones ,
Little Texas , Dana McVicker , Tanya Tucker and Porter Wagoner all sing background vocals on the final chorus .
</item 4>

<item 5>
There's a Guy Works Down the Chip Shop Swears He's Elvis
`` Walking Down Madison '' `` Soho Square '' With The Pogues `` Fairytale of New York '' Related articles Ewan MacColl Steve Lillywhite Retrieved from ``
https://en.wikipedia.org/w/index.php?title=There%27s_a_Guy_Works_Down_the_Chip_Shop_Swears_He%27s_Elvis&oldid=799608311 '' Categories : 1981 singles 1981 songs
Elisabeth Andreassen songs Kirsty MacColl songs Songs written by Kirsty MacColl Songs about Elvis Presley Polydor Records singles Hidden categories : Articles
lacking reliable references from March 2008 All articles lacking reliable references Talk About Wikipedia Svenska Edit links This page was last edited on 8
September 2017 , at 19 : 12 . About Wikipedia
</item 5>

<item 6>
Rip It Up (Orange Juice song)
It marked a departure from their previous guitar - pop based material , instead utilising Chic style guitar - funk and a bubbling Roland TB - 303 synthesiser
bassline , becoming the first chart single to feature the instrument . The song also features a snatch of the guitar riff from `` Boredom '' , a song by
Buzzcocks that featured on their debut Spiral Scratch EP . The riff chimes briefly in , just as Collins namechecks the song in the lyrics claiming that `` ...
and my favourite song is entitled ' Boredom ' . '' Backing vocals on the song were provided by Paul Quinn , the lead singer of fellow Scottish band Bourgie
Bourgie , with whom Collins would later record a single in 1984 , a cover of the Velvet Underground song `` Pale Blue Eyes . '' Music video ( edit ) The video
opens with the band in a futuristic , but cheaply constructed , control room as they sing , dance and operate various controls . The band then watch themselves
on a monitor screen as they walk down a rainy British high street dressed in incongruous , brightly coloured summer clothes .
</item 6>

<item 7>
Neil Diamond considered a song about a songwriter’s despair one of his all-time favorites, later realizing through analysis that it reflected his own early
struggles. He began as a Brill Building songwriter, first succeeding with Jay and the Americans’ “Sunday and Me” in 1965, then writing Monkees hits including
“I’m a Believer.” Although other artists’ versions came out before his own recordings, they helped establish his fame as both songwriter and performer.
</item 7>

<item 8>
There's a Guy Works Down the Chip Shop Swears He's Elvis
Retrieved 2014 - 10 - 30 . Jump up ^ Information at Svensk mediedatabas External links ( edit ) freeworld - Kirsty MacColl fansite Kirsty MacColl Studio albums
Desperate Character Kirsty MacColl Kite Electric Landlady Titanic Days Tropical Brainstorm Compilations Galore Notable singles `` They Do n't Know '' `` Keep
Your Hands Off My Baby '' `` There 's a Guy Works Down the Chip Shop Swears He 's Elvis '' `` You Still Believe in Me '' `` Terry '' `` A New England '' `` Days
'' `` Do n't Come The Cowboy With Me Sonny Jim ! ''
</item 8>

<item 9>
Closing Time (album)
The songs on Closing Time are often noted for their lyrical content and vary in form . `` Ol ' ' 55 '' narrates the story of a man riding `` lickety splitly ''
in a car and is often seen as a song about escapism , `` like his near - contemporary Bruce Springsteen . '' This theme is also present in `` Old Shoes '' which
narrates another story about `` a footloose young stud hitting the road and semi-sneering '' , particularly in lyrics such as `` your tears can not bind me
anymore '' and `` my heart was not born to be tamed . '' Other lyrics on the album are described as melancholic , particularly `` Lonely '' , `` I Hope That I
Do n't Fall in Love with You '' and `` Grapefruit Moon '' , which are `` both self - conscious and lacklustre . '' The intro to `` Midnight Lullaby '' borrows
lyrics from the English nursery rhyme `` Sing a Song of Sixpence '' . This form of song - writing became a lifelong habit of Waits following the writing of ``
Midnight Lullaby '' , in which he `` assembled lyrics from fragments of oral tradition . ''
</item 9>

<item 10>
Let My Love Open the Door
Chris Thomas Pete Townshend UK singles chronology `` Rough Boys '' ( 1980 ) `` Let My Love Open the Door '' ( 1980 ) `` Keep on Working '' ( 1980 ) `` Rough
Boys '' ( 1980 ) `` Let My Love Open the Door '' ( 1980 ) `` Keep on Working '' ( 1980 ) Pete Townshend US singles chronology `` Keep Me Turning '' ( 1977 ) (
with Ronnie Lane ) Keep Me Turning1977 `` Let My Love Open the Door '' ( 1980 ) Let My Love Open the Door1980 `` A Little Is Enough '' ( 1980 ) A Little Is
Enough 1980 `` Let My Love Open the Door '' is a song written and performed by Pete Townshend from his 1980 album Empty Glass . It reached the top ten in the
United States in that same year , reaching number nine . It reached number five in Canada .
</item 10>

<item 11>
Neil Diamond
He did songwriting wherever he could , including on buses , and used an upright piano above the Birdland Club in New York City . One of the causes of this early
nomadic life as a songwriter was due to his songs having too many words : `` I 'd spent a lot of time on lyrics , and they were looking for hooks , and I did
n't really understand the nature of that , '' he says . During those lean years , he was only able to sell about one song a week , barely enough to survive on .
He found himself only earning enough to spend 35 cents a day on food ( US $3 in 2017 dollars ) . However , the privacy he had above the Birdland Club allowed
him to focus on writing without distractions ; as he explained , `` Something new began to happen . I was n't under the gun , and suddenly interesting songs
began to happen , songs that had things none of the others did . '' Among them were `` Cherry , Cherry '' and `` Solitary Man '' . `` Solitary Man '' was the
first record that Diamond recorded in his own name that made the charts .
</item 11>

<item 12>
All I Want for Christmas Is My Two Front Teeth
The song was introduced in 1948 by singing group The Satisfiers on Perry Como 's radio show , and originally recorded by Spike Jones & His City Slickers on
December 6 , 1947 , with lead vocal by George Rock . That version reached the top of the pop charts in 1948 , and again in 1949 . The song has also been
recorded by numerous other singers and performers , including Ray Stevens , George Strait , Danny Kaye with The Andrews Sisters , Urbie Green , The Platters ,
Dread Zeppelin , The Kelly Family , Nat King Cole ( reportedly Gardner 's favorite version ) , The Chipmunks , the Hampton String Quartet , The Three Stooges
and Count von Count of Sesame Street . In the versions by Spike , The Chipmunks ( Theodore on lead vocals ) , and Ray Stevens , the song ends with the performer
shouting the words `` Happy New Year ! ! ! '' Homer and Jethro parodied the song as `` All I Want for Christmas Is My Upper Plate '' , on their 1968 album Cool
Crazy Christmas .
</item 12>

<item 13>
Neil Diamond wrote songs wherever he could, including buses and an upright piano above New York’s Birdland Club. Early on, his lyric-heavy songs lacked the
hooks publishers wanted, and he sold only about one song a week, surviving on 35 cents a day for food. The privacy at Birdland helped him develop a new style,
producing songs such as “Cherry, Cherry” and “Solitary Man,” his first charting record under his own name.
</item 13>

<item 14>
A Whiter Shade of Pale
Lyrics ( edit ) Reid got the title and starting point for the song at a party . He overheard someone at the party saying to a woman , `` You 've turned a whiter
shade of pale '' , and the phrase stuck in his mind . The original lyrics had four verses , of which only two are heard on the original recording . The third
verse has been heard in live performances by Procol Harum , and more seldom also the fourth . The author of Procol Harum : Beyond the Pale , Claes Johansen ,
suggests that the song `` deals in metaphorical form with a male / female relationship which after some negotiation ends in a sexual act '' . This is supported
by Tim de Lisle in Lives of the Great Songs , who remarks that the lyrics concern a drunken seduction , which is described through references to sex as a form
of travel , usually nautical , using mythical and literary journeys . Other observers have also commented that the lyrics concern a sexual relationship .
</item 14>

<item 15>
There's a Guy Works Down the Chip Shop Swears He's Elvis
Swears He 's Elvis '' ( 1981 ) `` See That Girl '' ( 1981 ) `` Keep Your Hands Off My Baby '' ( 1981 ) `` There 's a Guy Works Down the Chip Shop Swears He 's
Elvis '' ( 1981 ) `` See That Girl '' ( 1981 ) `` There 's a Guy Works Down the Chip Shop Swears He 's Elvis '' was Kirsty MacColl 's first hit single ,
charting in the UK at # 14 in 1981 , and remaining in the charts for nine weeks . It reached # 9 in the Irish charts . A promotional version was released in the
USA , which instead referenced a truck stop as opposed to the very British chip shop , but this was only available to DJs and did not get a full release .
Norwegian singer Elisabeth Andreasson covered the song on her 1981 country album Angel of the Morning , with lyrics in Swedish by Hasse Olsson as `` Killen ner
' på Konsum svär att han är Elvis '' ( `` The guy down Konsum '' swears he 's Elvis ) .
</item 15>

<item 16>
The passage says a speaker once expressed himself through violence but is changing, a message Womack reads as encouraging listeners to change their angst-ridden
ways. “Fixing a Hole” was recorded at Regent Sound after Abbey Road could not accommodate a last-minute session. For “She’s Leaving Home,” Mike Leander arranged
the strings while Martin was busy with Cilla Black; Martin later conducted them. Emerick had first used the referenced recording technique on “Yellow Submarine”
in 1966
</item 16>

<item 17>
Kirsty MacColl’s country-pop single “There’s a Guy Works Down the Chip Shop Swears He’s Elvis,” co-written with Philip Rambow, was released by Polydor in May
1981 from *Desperate Character*. Her first hit, it reached No. 14 in the UK, staying on the chart for nine weeks, and No. 9 in Ireland. A US promotional version
substituted “truck stop” for “chip shop.” Elisabeth Andreasson covered
</item 17>

<item 18>
There's a Guy Works Down the Chip Shop Swears He's Elvis
There 's a Guy Works Down the Chip Shop Swears He 's Elvis - wikipedia There 's a Guy Works Down the Chip Shop Swears He 's Elvis Jump to : navigation , search
This article relies too much on references to primary sources . Please improve this by adding secondary or tertiary sources . ( March 2008 ) ( Learn how and
when to remove this template message ) `` There 's a Guy Works Down the Chip Shop , Swears He 's Elvis '' Single by Kirsty MacColl from the album Desperate
Character A-side `` There 's a Guy Works Down the Chip Shop Swears He 's Elvis '' B - side `` Hard To Believe There 's a Guy ... ( country version ) '' Released
May 1981 Format 7 '' Vinyl Genre Country pop Label Polydor Songwriter ( s ) Kirsty MacColl / Philip Rambow Producer ( s ) Barry Farmer Kirsty MacColl singles
chronology `` Keep Your Hands Off My Baby '' ( 1981 ) `` There 's a Guy Works Down the Chip Shop ,
</item 18>

<item 19>
There's a Guy Works Down the Chip Shop Swears He's Elvis
Track listing ( edit ) `` There 's a Guy Works Down the Chip Shop Swears He 's Elvis '' ( K. MacColl / P. Rambow ) `` Hard to Believe '' ( K. MacColl ) `` There
's a Guy Works Down the Chip Shop Swears He 's Elvis ( country version ) '' ( K. MacColl / P. Rambow ) References ( edit ) Jump up ^ `` There 's a Guy Works
Down the Chip Shop Swears He 's Elvis - Kirsty MacColl '' . Retrieved 2014 - 10 - 30 . Jump up ^ `` There 's a Guy Works Down the Chip Shop Swears He 's Elvis 7
'' single - Kirsty MacColl `` . Retrieved 2014 - 10 - 30 .
</item 19>

<item 20>
A Whiter Shade of Pale
You 're a Rich Man '' by The Beatles Procol Harum Gary Brooker Geoff Dunn Matt Pegg Josh Phillips Geoff Whitehorn Dave Ball Graham Broad Dave Bronze Pete Brown
Mark Brzezicki Alan Cartwright Chris Copping Matthew Fisher Mick Grabham Bobby Harrison David Knights Dee Murray Keith Reid Tim Renwick Ray Royer Don Snow Peter
Solley Henry Spinetti Jerry Stevenson Robin Trower Ian Wallace B.J.
</item 20>
=== END ITEM id=01928fdddf09c2c8 ===

=== ITEM id=e6fbd33aea59b310 ===
Gold sentences and facts:
Sentence 0: Samsung Galaxy S7 and Samsung Galaxy S7 Edge are Android smartphones manufactured and marketed by Samsung Electronics.
  Fact 0.0: Samsung Galaxy S7 is an Android smartphone.
  Fact 0.1: Samsung Galaxy S7 Edge is an Android smartphone.
  Fact 0.2: Samsung Galaxy S7 and S7 Edge are manufactured by Samsung Electronics.
  Fact 0.3: Samsung Galaxy S7 and S7 Edge are marketed by Samsung Electronics.
Sentence 1:  The S7 series serves as the successor to the Galaxy S6, S6 Edge and S6 Edge+ released in 2015.
  Fact 1.0: The S7 series is the successor to the Galaxy S6.
  Fact 1.1: The S7 series is the successor to the Galaxy S6 Edge.
  Fact 1.2: The S7 series is the successor to the Galaxy S6 Edge+.
  Fact 1.3: The Galaxy S6, S6 Edge and S6 Edge+ were released in 2015.
Sentence 2: Samsung Galaxy S6, Samsung Galaxy S6 Edge, and Samsung Galaxy S6 Edge+ are Android smartphones manufactured and marketed by Samsung Electronics.
  Fact 2.0: Samsung Galaxy S6 is an Android smartphone.
  Fact 2.1: Samsung Galaxy S6 Edge is an Android smartphone.
  Fact 2.2: Samsung Galaxy S6 Edge+ is an Android smartphone.
  Fact 2.3: Samsung Galaxy S6, S6 Edge and S6 Edge+ are manufactured by Samsung Electronics.
  Fact 2.4: Samsung Galaxy S6, S6 Edge and S6 Edge+ are marketed by Samsung Electronics.
Sentence 3:  The S6 line serves as a successor to the Galaxy S5.
  Fact 3.0: The S6 line is a successor to the Galaxy S5.
Sentence 4:  The S6 and S6 Edge smartphones were officially unveiled in the first "Samsung Unpacked 2015" event at Mobile World Congress on 1 March 2015, while the bigger S6 Edge+ was officially unveiled together with the Samsung Galaxy Note 5 in the second "Samsung Unpacked 2015" event at New York on 13 August 2015.
  Fact 4.0: The S6 was officially unveiled in the first Samsung Unpacked 2015 event.
  Fact 4.1: The S6 Edge was officially unveiled in the first Samsung Unpacked 2015 event.
  Fact 4.2: The first Samsung Unpacked 2015 event was held at Mobile World Congress on 1 March 2015.
  Fact 4.3: The S6 Edge+ was officially unveiled together with the Samsung Galaxy Note 5.
  Fact 4.4: The S6 Edge+ was officially unveiled in the second Samsung Unpacked 2015 event.
  Fact 4.5: The second Samsung Unpacked 2015 event was held in New York on 13 August 2015.

Retrieved items:
<item 1>
2017 China Touring Car Championship
The 2017 China Touring Car Championship, also known for sponsorship reasons as the 2017 Sinopec Lubricants China Touring Car Championship, is the ninth season
of the China Touring Car Championship.

 In the Super Cup class, Zhang Zhendong enters the season as defending champion, with Changan Ford Racing Team defending manufacturers' champions.

 In the China Production class, Yang Xi enters the season as defending champion, with Beijing Hyundai Modern Aspect Racing Team defending manufacturers'
champions.
</item 1>

<item 2>
Seoulite (album)
Seoulite is the second album by South Korean singer Lee Hi.

 The album marked her comeback to the Korean music scene after a three-year hiatus following the release of her debut studio album, "First Love", in 2013.

 The album was released first in a half album format, the first half being released on March 9, 2016 and the full album released digitally in April 20, 2016,
and physically a week later.
</item 2>

<item 3>
Volvo S40
The Volvo S40 is a compact luxury car marketed and produced by the Swedish manufacturer Volvo Cars from 1995 to 2012 across two generations.
</item 3>

<item 4>
Samsung SGH-T919
The Samsung Behold SGH-T919 is a touch-screen, 3G candybar-style mobile phone introduced by Samsung late in 2008.

 The Behold is one of the first Samsung mobile phones released to have a touch-screen along with the Samsung Omnia, the Samsung Instinct, the Samsung Eternity,
and the Samsung Tocco.

 The Behold is the "American" release of Samsung Tocco, which is only sold in Europe, Asia and Australia so the features and design of both of these phones are
similar.

 Some of the Behold's biggest competitors were Apple's iPhone, T-Mobile G1 (HTC Dream), LG Dare, Samsung Instinct, and Samsung Eternity.

 It was only available only to customers of T-Mobile.
</item 4>

<item 5>
Samsung SGH-D500
The SGH-D500 has been succeeded by the Samsung SGH-D600.

 There is a very similar variant handset, the SGH-D500E.
</item 5>

<item 6>
Volvo C30
The Volvo C30 is a near-luxury compact hatchback, manufactured and marketed by Volvo Cars for model years 2006-2013, available across its single generation as a
three-door hatchback.

 Powered by inline-four and straight-five engines, the C30 is variant of the Volvo S40/V50/C70 range, sharing the same Ford C1/Volvo P1 platform.

 Volvo marketed the C30 as a premium hatchback / sports coupe.
</item 6>

<item 7>
Volvo S70
The Volvo S70 was a compact executive car produced by Volvo Cars from 1996 to 2000.

 The S70 was essentially a facelifted 850 saloon.

 The S70 was replaced with the Volvo S60.
</item 7>

<item 8>
Samsung Galaxy S7
Samsung Galaxy S7 and Samsung Galaxy S7 Edge are Android smartphones manufactured and marketed by Samsung Electronics.

 The S7 series serves as the successor to the Galaxy S6, S6 Edge and S6 Edge+ released in 2015.

 The phones were officially unveiled on 21 February 2016, during a Samsung press conference at Mobile World Congress, with a European and North American release
on 11 March 2016.
</item 8>

<item 9>
Samsung Galaxy Tab 8.9
The Samsung Galaxy Tab 8.9 is an Android-based tablet computer designed and manufactured by Samsung, introduced on 22 March 2011 at CTIA wireless convention in
its Samsung Unpacked event in Orlando.

 It is part of the Samsung Galaxy Tab series, and features an 8.9-inch display and a 1 GHz dual-core Nvidia Tegra 2 processor.
</item 9>

<item 10>
Hidden Expedition
Hidden Expedition is a series of single player hidden object casual games developed by the internal studios of Big Fish Games for the first five installments
(using Big Fish Games Framework as the engine, and with the help of Flood Light Games in the 5th game), and by Eipix Entertainment for all subsequent
installments.

 As of September 2017, a total of fifteen games in the series have been released.

 The Hidden Expedition series marks the second major hidden object game brand from Big Fish Games.

 The second game in the series, "Hidden Expedition: Everest", would go on to be the first game Big Fish released to the iPhone.
</item 10>

<item 11>
Black (TV series)
Black () is an upcoming fantasy-thriller South Korean television series starring Song Seung-heon, Go Ara, Lee El and Kim Dong-jun.

 It is set to air on OCN starting October 14, 2017 on Saturdays and Sundays at 22:20 (KST) time slot, replacing "Save Me".
</item 11>

<item 12>
Volvo S90
The Volvo S90 is an executive sedan manufactured and marketed by Swedish automaker Volvo Cars since 2016.

 Its estate variant is called the Volvo V90.
</item 12>

<item 13>
Samsung Galaxy S6
Samsung Galaxy S6, Samsung Galaxy S6 Edge, and Samsung Galaxy S6 Edge+ are Android smartphones manufactured and marketed by Samsung Electronics.

 The S6 line serves as a successor to the Galaxy S5.

 The S6 and S6 Edge smartphones were officially unveiled in the first "Samsung Unpacked 2015" event at Mobile World Congress on 1 March 2015, while the bigger
S6 Edge+ was officially unveiled together with the Samsung Galaxy Note 5 in the second "Samsung Unpacked 2015" event at New York on 13 August 2015.

 Alongside the S6, Samsung also unveiled the S6 Edge (and later on the bigger S6 Edge+), a variant whose screen is wrapped along the sides of the device; the
curvature is usable for several additional features.

 The Galaxy S6 and S6 Edge were released on 10 April 2015 in 20 countries while the S6 Edge+ was released on 21 August 2015 in 20 countries.
</item 13>

<item 14>
Samsung SGH-E900
The Samsung E900, introduced in 2006, is a high-end mobile phone and is derived from Samsung's D500-D600-D800 series of slide phones.

 It is of a slide-up design and has touch-sensitive keys, similar to the LG Chocolate (KG800).

 It was one of the most popular phones at the time but was discontinued late 2007 when buyers then turned their attention to the Samsung D900i, followed by the
Samsung U600, which was the slimmest phone by Samsung with a thickness of 1.09 cm until the E840 was released.
</item 14>

<item 15>
Samsung Ativ S
The Samsung ATIV S is a touchscreen, slate smartphone manufactured by Samsung Electronics running the Windows Phone 8 operating system, upgradeable to Windows
Phone 8.1.

 The ATIV S is Samsung's first Windows Phone 8 device, and one of the first devices under its ATIV series of Microsoft Windows-based products.

 It was shown at the IFA 2012 in Berlin and was the first Windows Phone 8 device to be officially unveiled, ahead of the Nokia Lumia 920.
</item 15>

<item 16>
Samsung REX
The Samsung REX series is a range of Samsung smartphones and feature phones, ranging from low to mid-end phones, running a Java-based operating system with
Samsung's TouchWiz user interface.

 It is currently one of the Samsung line of devices that are aimed at the budget phone market alongside lower end Samsung Galaxy devices.

 Its main competition includes the Nokia Asha range and Firefox OS.
</item 16>

<item 17>
My Phone
My Phone is an online service with a companion mobile client application from Microsoft.

 The service, which launched on October 6, 2009, provides a free mobile phone back-up solution by wirelessly synchronizing contacts, calendar appointments,
tasks, text messages, browser favorites, photos, music, video and documents with a password-protected online portal where users can access and manage their
information.

 The service also enables photo sharing and, in some markets, a set of features for dealing with a lost phone that are sold as a Premium Package requiring a
one-time fee.

 My Phone supports Windows Mobile OS versions 6.0, 6.1 and 6.5 and is available globally in 25 languages.

 The service uses Windows Live ID for authentication and the Windows Live server infrastructure for storing user information.

 On June 8, 2011, Microsoft announced that My Phone would be discontinued with sync from phones ending on August 7, 2011 and website access to data ending on
October 6, 2011.

 Data (Contacts, calendar entries, text messages and photos) will be moved to SkyDrive.
</item 17>

<item 18>
Samsung Galaxy S Duos 2
Samsung Galaxy S Duos 2 is a version of Samsung Galaxy Trend Plus with dual SIM Android smartphone, produced and marketed by Samsung Electronics, which serves
as an immediate successor to the original Galaxy S Duos, which is made in second quarter of 2012.

 Unveiled on 30 November 2013 at some Asian markets, it was initially released on December 5, 2013 in several countries.

 In contrast with other dual sim Samsung models, this phone is a part of the high-end "S" series, this is why it is marketed as a part of the "Galaxy S" family.

 Despite being called as a direct successor to the original S Duos phone, external and physical design of the model is identical to the original model, placing
emphasis on internal upgrades such as upgraded processor and updated Operating System software.
</item 18>

<item 19>
Samsung SGH-D500
The Samsung SGH-D500 is a slider-style mobile phone created by Samsung.

 It was announced in Q4 2004 as a replacement to the popular Samsung E800.

 It has a 1.3 megapixel digital camera with an integrated LED flash.

 The phone can be purchased in various colors such as black, grey/silver, silver/white, silver/blue, black/blue, and black/silver.

 The D500 won the prestigious award "the worlds best cellphone" at the 3GSM world congress in Cannes, 2005.

 The SGH-D500 was popular with consumers because of the large screen-size to front-surface ratio, the smooth button and sliding action, powerful flash, and good
video/photograph/sound quality.

 The D500 was regarded as compact and as having a good feature set for its time.

 Samsung experienced remarkable success with the introduction of the D500 and has therefore introduced several other slider-style mobile phones in recent years,
some fairly successful, others not so much.

 This phone helped to popularise the 'active' sliding phone concept across all brands.

 The SGH-D500 has been succeeded by the Samsung SGH-D600.
</item 19>

<item 20>
Samsung Galaxy Gear
The Samsung Galaxy Gear is a smartwatch produced by Samsung Electronics in the Samsung Gear family of devices.

 Unveiled during a "Samsung Unpacked" event in Berlin, Germany on September 4, 2013, the device serves as a companion for all Samsung Galaxy smartphones and
tablets which run Android 4.3 or newer; it was released on September 25, 2013.

 Originally released as an Android-based device, Samsung replaced the operating system with Tizen through the May 2014 software update.
</item 20>
=== END ITEM id=e6fbd33aea59b310 ===

=== ITEM id=b8a3d4aeaaac31dc ===
Gold sentences and facts:
Sentence 0: Callability -- Some bonds give the issuer the right to repay the bond before the maturity date on the call dates ; see call option . These bonds are referred to as callable bonds . Most callable bonds allow the issuer to repay the bond at par . With some bonds , the issuer has to pay a premium , the so - called call premium . This is mainly the case for high - yield bonds . These have very strict covenants , restricting the issuer in its operations . To be free from these covenants , the issuer can repay the bonds early , but only at a high cost .
  Fact 0.0: Some bonds give the issuer the right to repay the bond before the maturity date on the call dates.
  Fact 0.1: Bonds that give the issuer this right are referred to as callable bonds.
  Fact 0.2: Most callable bonds allow the issuer to repay the bond at par.
  Fact 0.3: With some bonds, the issuer has to pay a premium, called the call premium.
  Fact 0.4: Call premiums are mainly the case for high-yield bonds.
  Fact 0.5: High-yield bonds have very strict covenants that restrict the issuer in its operations.
  Fact 0.6: To be free from these covenants, the issuer can repay high-yield bonds early.
  Fact 0.7: Repaying high-yield bonds early to be free from covenants is possible only at a high cost.

Retrieved items:
<item 1>
Bond (finance)
Optionality : Occasionally a bond may contain an embedded option ; that is , it grants option - like features to the holder or the issuer : Callability -- Some
bonds give the issuer the right to repay the bond before the maturity date on the call dates ; see call option . These bonds are referred to as callable bonds .
Most callable bonds allow the issuer to repay the bond at par . With some bonds , the issuer has to pay a premium , the so - called call premium . This is
mainly the case for high - yield bonds . These have very strict covenants , restricting the issuer in its operations . To be free from these covenants , the
issuer can repay the bonds early , but only at a high cost . Putability -- Some bonds give the holder the right to force the issuer to repay the bond before the
maturity date on the put dates ; see put option . These are referred to as retractable or putable bonds . Call dates and put dates -- the dates on which
callable and putable bonds can be redeemed early . There are four main categories : A Bermudan callable has several call dates , usually coinciding with coupon
dates .
</item 1>

<item 2>
Bond (finance)
The name `` coupon '' arose because in the past , paper bond certificates were issued which had coupons attached to them , one for each interest payment . On
the due dates the bondholder would hand in the coupon to a bank in exchange for the interest payment . Interest can be paid at different frequencies : generally
semi-annual , i.e. every 6 months , or annual . Bond issued by the Dutch East India Company in 1623 Yield ( edit ) The yield is the rate of return received from
investing in the bond . It usually refers either to The current yield , or running yield , which is simply the annual interest payment divided by the current
market price of the bond ( often the clean price ) . The yield to maturity , or redemption yield , which is a more useful measure of the return of the bond .
This takes into account the current market price , and the amount and timing of all remaining coupon payments and of the repayment due on maturity . It is
equivalent to the internal rate of return of a bond . Credit quality ( edit ) The quality of the issue refers to the probability that the bondholders will
receive the amounts promised at the due dates .
</item 2>

<item 3>
Bond (finance)
Book - entry bond is a bond that does not have a paper certificate . As physically processing paper bonds and interest coupons became more expensive , issuers (
and banks that used to collect coupon interest for depositors ) have tried to discourage their use . Some book - entry bond issues do not offer the option of a
paper certificate , even to investors who prefer them . Lottery bonds are issued by European and other states . Interest is paid as on a traditional fixed rate
bond , but the issuer will redeem randomly selected individual bonds within the issue according to a schedule . Some of these redemptions will be for a higher
value than the face value of the bond . War bond is a bond issued by a government to fund military operations during wartime . This type of bond has low return
rate . Serial bond is a bond that matures in installments over a period of time . In effect , a $100,000 , 5 - year serial bond would mature in a $20,000
annuity over a 5 - year interval . Revenue bond is a special type of municipal bond distinguished by its guarantee of repayment solely from revenues generated
by a specified revenue - generating entity associated with the purpose of the bonds .
</item 3>

<item 4>
Bond (finance)
The length of time until the maturity date is often referred to as the term or tenure or maturity of a bond . The maturity can be any length of time , although
debt securities with a term of less than one year are generally designated money market instruments rather than bonds . Most bonds have a term of up to 30 years
. Some bonds have been issued with terms of 50 years or more , and historically there have been some issues with no maturity date ( irredeemable ) . In the
market for United States Treasury securities , there are three categories of bond maturities : short term ( bills ) : maturities between one and five years ;
medium term ( notes ) : maturities between six and twelve years ; long term ( bonds ) : maturities longer than twelve years . Coupon ( edit ) The coupon is the
interest rate that the issuer pays to the holder . Usually this rate is fixed throughout the life of the bond . It can also vary with a money market index ,
such as LIBOR , or it can be even more exotic .
</item 4>

<item 5>
Bond (finance)
The most common types of bonds include municipal bonds and corporate bonds . The bond is a debt security , under which the issuer owes the holders a debt and (
depending on the terms of the bond ) is obliged to pay them interest ( the coupon ) or to repay the principal at a later date , termed the maturity date .
Interest is usually payable at fixed intervals ( semiannual , annual , sometimes monthly ) . Very often the bond is negotiable , that is , the ownership of the
instrument can be transferred in the secondary market . This means that once the transfer agents at the bank medallion stamp the bond , it is highly liquid on
the secondary market . Thus a bond is a form of loan or IOU : the holder of the bond is the lender ( creditor ) , the issuer of the bond is the borrower (
debtor ) , and the coupon is the interest . Bonds provide the borrower with external funds to finance long - term investments , or , in the case of government
bonds , to finance current expenditure . Certificates of deposit ( CDs ) or short - term commercial paper are considered to be money market instruments and not
bonds : the main difference is the length of the term of the instrument .
</item 5>

<item 6>
Bond (finance)
For other uses , see Bond ( disambiguation ) . Securities Securities ( show ) Banknote Bond Debenture Derivative Stock Markets ( show ) Stock market Commodity
market Foreign exchange market Futures exchange Over-the - counter market ( OTC ) Spot market Bonds by coupon ( show ) Fixed rate bond Floating rate note
Inflation - indexed bond Perpetual bond Zero - coupon bond Commercial paper Bonds by issuer ( show ) Corporate bond Government bond Municipal bond Pfandbrief
Equities ( stocks ) ( show ) Stock Share Initial public offering ( IPO ) Short selling Investment funds ( show ) Mutual fund Closed - end fund Exchange - traded
fund ( ETF ) Hedge fund Index fund Segregated fund Structured finance ( show ) Securitization Agency security Asset - backed security Mortgage - backed security
Commercial mortgage - backed security Residential mortgage - backed security Tranche Collateralized debt obligation Collateralized fund obligation
Collateralized mortgage obligation Credit - linked note Unsecured debt Derivatives ( show ) Forward Futures Option Swap Warrant Credit derivative Hybrid
security In finance , a bond is an instrument of indebtedness of the bond issuer to the holders . The most common types of bonds include municipal bonds and
corporate bonds .
</item 6>

<item 7>
Bond (finance)
The latter are often issued in tranches . The senior tranches get paid back first , the subordinated tranches later . Covered bonds are backed by cash flows
from mortgages or public sector assets . Contrary to asset - backed securities the assets for such bonds remain on the issuers balance sheet . Perpetual bonds
are also often called perpetuities or ' Perps ' . They have no maturity date . The most famous of these are the UK Consols , which are also known as Treasury
Annuities or Undated Treasuries . Some of these were issued back in 1888 and still trade today , although the amounts are now insignificant . Some ultra-long -
term bonds ( sometimes a bond can last centuries : West Shore Railroad issued a bond which matures in 2361 ( i.e. 24th century ) are virtually perpetuities from
a financial point of view , with the current value of principal near zero . Bearer bond is an official certificate issued without a named holder . In other
words , the person who has the paper certificate can claim the value of the bond .
</item 7>

<item 8>
Bond (finance)
Bonds and stocks are both securities , but the major difference between the two is that ( capital ) stockholders have an equity stake in a company ( that is ,
they are owners ) , whereas bondholders have a creditor stake in the company ( that is , they are lenders ) . Being a creditor , bondholders have priority over
stockholders . This means they will be repaid in advance of stockholders , but will rank behind secured creditors , in the event of bankruptcy . Another
difference is that bonds usually have a defined term , or maturity , after which the bond is redeemed , whereas stocks typically remain outstanding indefinitely
. An exception is an irredeemable bond , such as a consol , which is a perpetuity , that is , a bond with no maturity .
</item 8>

<item 9>
Bond (finance)
A European callable has only one call date . This is a special case of a Bermudan callable . An American callable can be called at any time until the maturity
date . A death put is an optional redemption feature on a debt instrument allowing the beneficiary of the estate of a deceased bondholder to put ( sell ) the
bond back to the issuer at face value in the event of the bondholder 's death or legal incapacitation . This is also known as a `` survivor 's option '' .
Sinking fund provision of the corporate bond indenture requires a certain portion of the issue to be retired periodically . The entire bond issue can be
liquidated by the maturity date ; if not , the remainder is called balloon maturity . Issuers may either pay to trustees , which in turn call randomly selected
bonds in the issue , or , alternatively , purchase bonds in open market , then return them to trustees . Bonds are often identified by its international
securities identification number , or ISIN , which is a 12 digit alphanumeric code that uniquely identifies debt securities .
</item 9>

<item 10>
Bond (finance)
The net proceeds that the issuer receives are thus the issue price , less issuance fees . The market price of the bond will vary over its life : it may trade at
a premium ( above par , usually because market interest rates have fallen since issue ) , or at a discount ( price below par , if market rates have risen or
there is a high probability of default on the bond ) . Others ( edit ) Indentures and Covenants -- An indenture is a formal debt agreement that establishes the
terms of a bond issue , while covenants are the clauses of such an agreement . Covenants specify the rights of bondholders and the duties of issuers , such as
actions that the issuer is obligated to perform or is prohibited from performing . In the U.S. , federal and state securities and commercial laws apply to the
enforcement of these agreements , which are construed by courts as contracts between issuers and bondholders . The terms may be changed only with great
difficulty while the bonds are outstanding , with amendments to the governing document generally requiring approval by a majority ( or super-majority ) vote of
the bondholders .
</item 10>
=== END ITEM id=b8a3d4aeaaac31dc ===

=== ITEM id=506ed10cdb6c493c ===
Gold sentences and facts:
Sentence 0: Karen Joy Fowler (born February 7, 1950) is an American author of science fiction, fantasy, and literary fiction.
  Fact 0.0: Karen Joy Fowler was born on February 7, 1950.
  Fact 0.1: Karen Joy Fowler is American.
  Fact 0.2: Karen Joy Fowler is an author of science fiction.
  Fact 0.3: Karen Joy Fowler is an author of fantasy.
  Fact 0.4: Karen Joy Fowler is an author of literary fiction.
Sentence 1: Charles Bruce Chatwin (13 May 194018 January 1989) was an English travel writer, novelist, and journalist.
  Fact 1.0: Charles Bruce Chatwin was born on 13 May 1940.
  Fact 1.1: Charles Bruce Chatwin died on 18 January 1989.
  Fact 1.2: Charles Bruce Chatwin was English.
  Fact 1.3: Charles Bruce Chatwin was a travel writer.
  Fact 1.4: Charles Bruce Chatwin was a novelist.
  Fact 1.5: Charles Bruce Chatwin was a journalist.

Retrieved items:
<item 1>
Christopher Guest
Christopher Haden-Guest, 5th Baron Haden-Guest (born February 5, 1948), simply known as Christopher Guest, is an English-American screenwriter, composer,
musician, director, actor, and comedian who holds dual British and American citizenship.

 Guest is most widely known in Hollywood for having written, directed and starred in his series of comedy films shot in mock-documentary (mockumentary) style.

 Many scenes and character backgrounds in Guest's films are written and directed, although actors have no rehearsal time and the ensemble improvise scenes while
filming them.

 The series of films began with "This Is Spinal Tap" (directed by Rob Reiner), and continued with "Waiting for Guffman", "Best In Show", "A Mighty Wind", "For
Your Consideration", and "Mascots".
</item 1>

<item 2>
First North Americans
First North Americans are a series of historical fiction novels published by Tor and written by husband and wife co-authors W. Michael Gear & Kathleen O'Neal
Gear.

 The series, which began with 1990's "People of the Wolf", explores various civilizations and cultures in prehistoric North America.

 It is comparable to Jean M. Auel's "Earth's Children" series, set in prehistoric Europe, but each of its books focuses on a different time period, location,
and set of characters.

 The first four novels form a coherent, more or less linear narrative, from the initial migration of Siberian peoples into what is now Canada and Alaska (People
of the Wolf) through the florescence of the Mississippian semi-urban mound-building culture, considered the "high-water mark" of North American pre-Columbian
civilization, around 1000 AD.

 The remaining novels cover a wide variety of times and settings, in no particular order, ranging from tropical Florida in the 6th millennium BC to the Chaco
Empire of the Southwest in the 13th century AD.
</item 2>

<item 3>
Lois McMaster Bujold
Lois McMaster Bujold ( ; born November 2, 1949) is an American speculative fiction writer.

 She is one of the most acclaimed writers in her field, having won the Hugo Award for best novel four times, matching Robert A. Heinlein's record, not counting
his Retro Hugo.

 Her novella "The Mountains of Mourning" won both the Hugo Award and Nebula Award.

 In the fantasy genre, "The Curse of Chalion" won the Mythopoeic Award for Adult Literature and was nominated for the 2002 World Fantasy Award for best novel,
and both her fourth Hugo Award and second Nebula Award were for "Paladin of Souls".

 In 2011 she was awarded the Skylark Award.

 In 2013 she was awarded the Forry Award.

 In 2017 she won a Hugo Award for Best Series, for the Vorkosigan Saga.
</item 3>

<item 4>
William Gibson
William Ford Gibson (born March 17, 1948) is an American-Canadian speculative fiction writer and essayist widely credited with pioneering the science fiction
subgenre known as cyberpunk.

 Beginning his writing career in the late 1970s, his early works were noir, near-future stories that explored the effects of technology, cybernetics, and
computer networks on humans—a "combination of lowlife and high tech"—and helped to create an iconography for the information age before the ubiquity of the
Internet in the 1990s.

 Gibson notably coined the term "cyberspace" in his short story "Burning Chrome" (1982) and later popularized the concept in his acclaimed debut novel
"Neuromancer" (1984).

 These early works have been credited with "renovating" science fiction literature after it had fallen largely into insignificance in the 1970s.
</item 4>

<item 5>
Kim Warwick
Kim Warwick (born 8 April 1952) is an Australian former professional male tennis player who competed on the ATP Tour from 1970–1987 reaching the final of the
singles Australian Open in 1980.

 He defeated over 35 players ranked in the top 10 including Guillermo Vilas, Raul Ramerez, Vitas Gerulaitis, Jan Kodeš, Bob Lutz and Arthur Ashe.

 Warwick's career-high singles ranking was World No. 15, achieved in 1981.

 He won three singles titles and 26 doubles, including Australian Open 1978 (with Wojtek Fibak) and Australian Open 1980 and 1981, Roland Garros 1986 and also a
runner-up in Australian Open 1985, all of them partnering fellow countryman Mark Edmondson.

 Partnering with Evonne Goolagong, he won the French Open 1972, defeating Françoise Dürr and Jean-Claude Barclay in the final 6–2, 6–4.

 Evonne and Kim were finalists in 1972 at Wimbledon against Rosie Casals and Ilie Năstase who won 6–4, 6–4.
</item 5>

<item 6>
Kathryn Drysdale
Kathryn Drysdale (born December 1981) is an English actress known for her role as Grace Shelley in The West End show "The Ruling Class" opposite James Mcavoy,
as Taylor in the movie "St Trinian's", Rhoda Swartz in Mira Nair's Vanity Fair, and Louise Brooks in the BBC comedy series "Two Pints of Lager and a Packet of
Crisps" from 2001 until her departure from the show in 2009.

 She has also starred in the fourth series of the ITV sitcom "Benidorm" and as Brownwell in William Boyd's award-winning "Any Human Heart" opposite Jim
Broadbent.

 She previously worked with Broadbent on Mira Nair's feature adaptation of William Thackery's "Vanity Fair" starring Reese Witherspoon.

 She played the role of mixed-race heiress Rhoda Swartz.

 She is also known for her role as Lizzie in the drama series "Tripping Over" by Mike Bullen.

 She appeared in "Doctor Who" as Bliss in the episode "Love & Monsters".

 She currently plays Meghan Markle in season 2 of "The Windsors".
</item 6>

<item 7>
Billy Kahora
Billy Kahora is a Kenyan writer and editor based in Nairobi.

 He was commended by the 2007 Caine Prize judges for his story "Treadmill Love".

 His stories "Urban Zoning" and "Gorilla’s Apprentice" were shortlisted for the prize in 2012 and 2014, respectively.

 He has written the non-fiction novella "The True Story of David Munyakei" the screenplay for "Soul Boy" and co-wrote "Nairobi Half Life".

 As Managing Editor of Kwani Trust, Kahora has edited seven issues of the "Kwani?

" journal.

 He is a contributing editor to the "Chimurenga Chronic".
</item 7>

<item 8>
Clinton Walker
Clinton Walker (born 1957) is an Australian writer, best known for his works on popular music but with a broader interest in social and cultural history and
theory.

 Sydney's "Sun-Herald" has called him "our best chronicler of Australian grass-roots culture."

 He has always been ahead of the curve.

 As "Rhythms" magazine said in 2015, "Like many of Walker’s projects, "Buried Country" was at least a decade ahead of its time," and as such he is remarkable as
a critic who has exerted a pro-active impact on Australian music and its development; groundbreaking books like "Inner City Sound" (1981) and "Buried Country"
(2000) especially have informed and inspired successive generations of musicians.

 Similarly, while he found best-selling success as Bon Scott's biographer, Walker's non-music books like "Football Life" (1998) and "Golden Miles" (2005) have
innovatively offered an appreciation of subjects hitherto hardly deemed worthy of serious consideration.
</item 8>

<item 9>
List of James Tiptree Jr. Award winners
The following is a list of winners and shortlisted works of the James Tiptree Jr.

 Award, an annual literary prize for works of science fiction or fantasy that expand or explore one's understanding of gender.

 It was initiated in February 1991 by science fiction authors Pat Murphy and Karen Joy Fowler, and is awarded and discussed yearly at WisCon.
</item 9>

<item 10>
Evonne Goolagong career statistics
This is a list of the main career statistics of Australian former tennis player Evonne Goolagong.

 During her career, which lasted from 1967 to 1983, Goolagong won seven singles titles at a Grand Slam event and was a runner-up on 11 occasions.

 In addition she won five Grand Slam doubles titles, partnering Margaret Court, Peggy Michel and Helen Gourlay, as well as one mixed doubles title with Kim
Warwick.

 In total she won 82 singles titles, 46 doubles titles and 4 mixed doubles titles.

 She achieved a No. 1 singles ranking for a two-week period in April–May 1976 although this was only officially recognized in 2007.

 She was a member of the Australian Federation Cup teams that won the cup in 1971, 1973 and 1974.
</item 10>

<item 11>
The Jane Austen Book Club
The Jane Austen Book Club is a 2004 novel by American author Karen Joy Fowler.

 The story, which takes place near Sacramento, California, centers on a book club consisting of five women and one man who meet once a month to discuss Jane
Austen's six novels.

 It was a critical success and became a national bestseller.
</item 11>

<item 12>
We Are All Completely Beside Ourselves
We Are All Completely Beside Ourselves is a 2013 novel by the American writer Karen Joy Fowler.

 The novel won the 2014 PEN/Faulkner Award for Fiction<ref name="The Guardian - 3 April 2014 - Karen Joy Fowler wins PEN/Faulkner award for fiction"> </ref> and
was also short-listed for the 2014 Man Booker Prize.
</item 12>

<item 13>
Penelope Fitzgerald
Penelope Fitzgerald (17 December 1916 – 28 April 2000) was an English Booker Prize-winning novelist, poet, essayist and biographer.

 In 2008, "The Times" included her in a list of "the 50 greatest British writers since 1945".

 In 2012, "The Observer" named her final novel, "The Blue Flower" one of "the ten best historical novels".
</item 13>

<item 14>
Always (short story)
"Always" is a science fiction short story written by Karen Joy Fowler.

 Originally published in the April/May 2007 issue of "Asimov's Science Fiction", it won the 2007 Nebula Award for Best Short Story.

 It is collected in Fowler's "What I Didn't See".
</item 14>

<item 15>
Mollie Gillen
Mollie Gillen (née Woolnough; 1908–2009) was an Australian historian, researcher, writer and novelist.

 Her work on the First Fleet, in "The search for John Small," "First Fleeter" and The Founders of Australia: A Biographical Dictionary of the First Fleet,
explored the idea that many of the founding families of Australia were descended from the convict population, rather than those sent to guard them.

 Gillen's article Maud Montgomery: The Girl Who Wrote Green Gables instigated a new era in scholarship on Lucy Maud Montgomery.
</item 15>

<item 16>
Bruce Chatwin
Charles Bruce Chatwin (13 May 194018 January 1989) was an English travel writer, novelist, and journalist.

 His first book, "In Patagonia" (1977), established Chatwin as a travel writer, although he considered himself instead a storyteller, interested in bringing to
light unusual tales.

 He won the James Tait Black Memorial Prize for his novel "On the Black Hill" (1982) and his novel "Utz" (1988) was shortlisted for the Man Booker Prize.

 In 2008 "The Times" named Chatwin #46 on their list of "50 Greatest British Writers Since 1945."
</item 16>

<item 17>
Bruce Rowland
Bruce Rowland (born May 9, 1942 in Melbourne) is a well-known Australian composer.

 He composed the soundtrack for the 1982 movie "The Man from Snowy River", as well as the soundtrack for its 1988 sequel "The Man from Snowy River II" (which
has the United States title of "Return to Snowy River", and the United Kingdom title of "The Untamed").

 Both films were based on Banjo Paterson's poem The Man from Snowy River.

 His other film scores include "Now and Forever" (1983), "Phar Lap" (1983), "Bushfire Moon" (1987), "Cheetah" (1989), "Weekend with Kate" (1990), "Gross
Misconduct" (1993), "Andre" (1994), "Lightning Jack" (1994), "Zeus and Roxanne" (1997) and the TV movie "" (1997).
</item 17>

<item 18>
The Jane Austen Book Club (film)
The Jane Austen Book Club is a 2007 American romantic drama film written and directed by Robin Swicord.

 The screenplay, adapted from the 2004 novel of the same name by Karen Joy Fowler, focuses on a book club formed specifically to discuss the six novels written
by Jane Austen.

 As they delve into Austen's literature, the club members find themselves dealing with life experiences that parallel the themes of the books they are reading.
</item 18>

<item 19>
Maurice Browne
Maurice Browne (12 February 1881 – 21 January 1955), born in Reading, England, was best known as a theater producer in the United States and the UK.

 The Cambridge-educated Browne was also a poet, actor, and theater director.

 He has been credited, along with his then-wife Ellen Van Volkenburg, with being the founder of the Little Theatre Movement in America through his work with the
Chicago Little Theatre.

 Browne and Van Volkenburg went on to found the department of drama at the Cornish School in Seattle in 1918, now Cornish College of the Arts.

 Browne's greatest triumph came in 1929 when he produced "Journey's End", by R. C. Sherriff in London.
</item 19>

<item 20>
Karen Joy Fowler
Karen Joy Fowler (born February 7, 1950) is an American author of science fiction, fantasy, and literary fiction.

 Her work often centers on the nineteenth century, the lives of women, and alienation.
</item 20>
=== END ITEM id=506ed10cdb6c493c ===
