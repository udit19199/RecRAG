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

=== ITEM id=d7fb11e9c52d8376 ===
Gold sentences and facts:
Sentence 0:  The band never played live or released any recordings, and, like London SS and Masters of the Backside, are more famed for the number of band members that later became well known, including: Sid Vicious of the Sex Pistols, Keith Levene (an early member of The Clash and later of Public Image Ltd) and Palmolive and Viv Albertine, who went on to play in The Slits.
  Fact 0.0: The band never played live.
  Fact 0.1: The band never released any recordings.
  Fact 0.2: Like London SS, the band is more famed for the number of band members who later became well known.
  Fact 0.3: Like Masters of the Backside, the band is more famed for the number of band members who later became well known.
  Fact 0.4: Sid Vicious is listed as a band member who later became well known as a member of the Sex Pistols.
  Fact 0.5: Keith Levene is listed as a band member who later became well known.
  Fact 0.6: Keith Levene was an early member of The Clash.
  Fact 0.7: Keith Levene was later a member of Public Image Ltd.
  Fact 0.8: Palmolive is listed as a band member who later became well known.
  Fact 0.9: Viv Albertine is listed as a band member who later became well known.
  Fact 0.10: Viv Albertine went on to play in The Slits.
Sentence 1:  Despite never playing live, they were interviewed by a fanzine named "SKUM", in which Sid Vicious proclaimed "I'll just be the yob that I am now".
  Fact 1.0: The band was interviewed by a fanzine named SKUM despite never playing live.
  Fact 1.1: In the SKUM interview, Sid Vicious proclaimed 'I'll just be the yob that I am now'.
Sentence 2: Sid Vicious (born John Simon Ritchie, 10 May 1957 – 2 February 1979) was an English bassist and vocalist, most famous as a member of the influential punk rock band the Sex Pistols.
  Fact 2.0: Sid Vicious was born John Simon Ritchie.
  Fact 2.1: Sid Vicious was born on 10 May 1957.
  Fact 2.2: Sid Vicious died on 2 February 1979.
  Fact 2.3: Sid Vicious was an English bassist.
  Fact 2.4: Sid Vicious was an English vocalist.
  Fact 2.5: Sid Vicious was most famous as a member of the influential punk rock band the Sex Pistols.

Retrieved items:
<item 1>
SexIs
SexIs Magazine is a quarterly print publication and daily webzine devoted to sex and sexual culture, founded in 2008 by Web Merchants, parent company of sex toy
e-tailer EdenFantasys.com.

 The first print issue debuted in November 2009, distributed nationwide as an insert in "BUST magazine".

 The website publishes articles, columns, video presentations and news items daily.
</item 1>

<item 2>
Blitz Kids
The Blitz Kids were a group of young people who frequented the weekly Blitz club-night in Covent Garden, London in 1979-80, and are credited with launching the
New Romantic subcultural movement.

 It was Andrew Czezowski (Ex manager of The Damned) and Susan Carrington who went on to start The Roxy club with Barry Jones that introduced Steve Strange and
Rusty Egan to the Blitz in Covent Garden, which started the New Romantic Movement.

 Among the many attendees were Rusty Egan, Steve Strange, Boy George, Marilyn, Alice Temple, Perri Lister, Princess Julia, Philip Sallon, Carl Teper and Martin
Degville (later to be the frontman of Tony James' Sigue Sigue Sputnik).

 Crucially, the club lay between two art colleges (St Martin's School and Central School) and became a testbed for student fashion designers who set London
ablaze during the 1980s.
</item 2>

<item 3>
The Flowers of Romance (band)
The Flowers of Romance were an early punk band, formed in mid-1976 by Jo Faull and Sarah Hall.

 The band never played live or released any recordings, and, like London SS and Masters of the Backside, are more famed for the number of band members that
later became well known, including: Sid Vicious of the Sex Pistols, Keith Levene (an early member of The Clash and later of Public Image Ltd) and Palmolive and
Viv Albertine, who went on to play in The Slits.

 Despite never playing live, they were interviewed by a fanzine named "SKUM", in which Sid Vicious proclaimed "I'll just be the yob that I am now".
</item 3>

<item 4>
The Idols with Sid Vicious
The Idols with Sid Vicious is a concert album of former Sex Pistols bassist Sid Vicious performing with The Idols; though recorded in September 1978, it wasn't
released until 1993.

 Steve Dior provided a recording of this performance to the New Rose record label.

 It was originally released by the Fan Club division of New Rose.

 It was also released in Japan by Teichiku Records, under license from New Rose.
</item 4>

<item 5>
Bodies (Sex Pistols song)
"Bodies" is a Sex Pistols song about the shock of abortion from the 1977 album "Never Mind the Bollocks, Here's the Sex Pistols".

 The lyrics contain very graphic imagery about a terminated fetus and feature a great deal of profanity for the time: the third and final verse begins with a
couplet in which the word "fuck" is repeated five times in rapid succession.

 Along with the later "Belsen Was a Gas," it is probably the most graphic and controversial Sex Pistols song in both its subject matter and style.

 Musically, it is also the fastest and heaviest song in the Sex Pistols canon — characterized by thudding drums, droning buzzsaw guitar, and shouted vocals.

 As such, it can be considered a significant antecedent to the genres of hardcore, thrash, and speed metal that was to emerge in the 1980s.
</item 5>

<item 6>
The V.I.P.s (band)
That album was published in 1967 on Liberty Records and contained only five songs from two minutes to more than 15 minutes of psychedelic and almost meditative
state kind of music.
</item 6>

<item 7>
Boris the Spider
"Boris the Spider" is a song written by The Who's bass guitarist, John Entwistle.

 It appears as the second track of their 1966 album "A Quick One".

 This song is claimed to be Entwistle's first composition, and became a staple of live shows.

 This song, along with "My Wife", "Heaven and Hell" and "The Quiet One", were Entwistle's biggest songs to perform live.

 "The Quiet One" was written to replace this song and "My Wife", which Entwistle had become quite tired of singing.

 Though this song was popular, it was not released as a single in the US and the UK.

 In Japan, "Boris the Spider" was released as the B-side to "Whiskey Man" in 1967.
</item 7>

<item 8>
Can't Help Myself
"Can't Help Myself" is the first single released by the Australian synthpop/rock band Flowers, later known as Icehouse.

 It was released in May 1980 as a 7" vinyl single on independent label, Regular Records, five months ahead of debut album "Icehouse".

 A 10" vinyl single was released in July and had a cover depicting individual images of band members diagonally across the band's name and the single's title
(see infobox at right middle).

 It peaked at #10 on the Australian Singles Charts.
</item 8>

<item 9>
The V.I.P.s (band)
The V.I.P.s were a British R&B musical ensemble formed in Carlisle, Cumberland, (North West England) in late 1963, out of an earlier outfit known as The
Ramrods, who had formed in Carlisle in 1960.

 After a change of personnel in April 1967, the band changed their name to "Art", and released the album "Supernatural Fairy Tales".

 They also participated to a psychedelic bizarre album called "Featuring The Human Host And The Heavy Metal Kids" by a collective known as Hapshash and the
Coloured Coat, formed by Guy Stevens and an influential British graphic design and avant-garde musical partnership between Michael English and Nigel Waymouth.

 The musicians involved in that project were Mike Harrison on keys and vocals, Luther Grosvenor on guitars, Greg Ridley on bass and Mike Kellie on drums, as
well as performances by Stevens, English and Waymouth.

 It was the first time that the term "heavy metal" was ever used in music, even though that album had nothing to do with heavy metal music, being closer to
psychedelic music.
</item 9>

<item 10>
Revolution in the Classroom
"Revolution in the Classroom" was a single released by the Ex Pistols; despite its packaging, the record has nothing to do with the Sex Pistols.

 The single was released in 1989 on the STP Records label, pressed on various colours of vinyl.

 The song, along with its B-side "Schools Are Prisons", were both included on the Ex-Pistols album, "Deny".

 They also appear disguised as genuine Sex Pistols recordings on two Sex Pistols retrospective albums by former producer Dave Goodman, "Pirates of Destiny" (I
Swirled Records, 1989) and "We Have Cum For Your Children" (Skyclad Records, 1988).

Under the title "Revolution" the song appears on a German Sex Pistols compilation "Anarchy in the USA" from 1992 released on MBC records.

 CD 084-60322 LP 008-60321
</item 10>

<item 11>
Ex Pistols
The Ex Pistols were a scam act introduced in 1979 by one-time Sex Pistols producer Dave Goodman after his services were substituted for those of professional
producers.

 The Ex Pistols existed as a sound-alike band meant to mislead fans due to the similar music, name, and artwork, that led people to believe their songs were
actually new or lost Sex Pistols recordings.
</item 11>

<item 12>
The Aeroplane Flies High
The Aeroplane Flies High is a five-disc box set released by American alternative rock band The Smashing Pumpkins in 1996.

 It contains expanded versions of the five singles from their album "Mellon Collie and the Infinite Sadness" and also included a 44-page booklet with pictures
and writings by the band's lead singer Billy Corgan, as well as lyrics.

 A limited edition release, the box reached number 42 on the "Billboard" charts, and sold 300,000 units (1.5 million discs in all), generating a platinum disc
for the band.

 Originally intended to be limited to 200,000 copies, Virgin Records produced more after the original run sold out due to overwhelming and unexpected demand.

 The album was remastered in 2013 under the supervision of frontman Billy Corgan and reissued on vinyl and as a CD/DVD box set.
</item 12>

<item 13>
The Swindle Continues
The Swindle Continues is the first album released by the Ex Pistols in 1988.

 It consists of half Sex Pistols and half Ex Pistols material, and is the only Ex Pistols release that doesn't disguise itself as material completely by the Sex
Pistols.
</item 13>

<item 14>
Glen Matlock
Glen Matlock (born 27 August 1956) is an English musician best known for being the bass guitarist in the original line-up of the punk rock band the Sex Pistols.

 He is sometimes credited as a co-author on 10 of the 12 songs on "Never Mind the Bollocks, Here's the Sex Pistols", although he had left the band by the time
the record was released and the bass was played by Steve Jones.

 He also continues to make his own records and tour with various bands, including the Sex Pistols.
</item 14>

<item 15>
Sid Vicious
Sid Vicious (born John Simon Ritchie, 10 May 1957 – 2 February 1979) was an English bassist and vocalist, most famous as a member of the influential punk rock
band the Sex Pistols.
</item 15>

<item 16>
Nancy Spungen
Nancy Laura Spungen (February 27, 1958 – October 12, 1978) was the American girlfriend of Sex Pistols bassist Sid Vicious and a figure of the 1970s punk rock
scene.

 Spungen's life and death have been the subject of controversy among music historians and fans of the Sex Pistols.
</item 16>

<item 17>
We Can Get Together
"We Can Get Together" is the second single released by the Australian rock band Flowers, later known as Icehouse.

 It was released in October 1980, on the independent label Regular Records from their first album, "Icehouse", two weeks before the album itself was released.

 It peaked at #16 on the Australian Kent Music Report Singles Charts.
</item 17>

<item 18>
Love in Motion (song)
"Love in Motion" is the first new material released by the Australian rock synthpop band Icehouse as a 7" vinyl single-only in October 1981 on Regular Records
for the Australian market.

 The band had been known as Flowers until 27 June 1981 after which they changed their name to Icehouse, they had signed to Chrysalis Records and most of
Flowers' material was released under the new name into Europe, UK and US markets.

 "Love in Motion" peaked at #10 on the Australian singles charts.

 The B-side, "Goodnight, Mr. Matthews" was included on the 1982 album "Primitive Man" with "Love in Motion" included on the Chrysalis Records US / European
versions of the album, the UK 1983 version of the album was re-titled "Love in Motion".
</item 18>

<item 19>
Beasts of Bourbon
Beasts of Bourbon are an Australian alternative rock, blues rock band formed in August 1983, with James Baker on drums (ex-Hoodoo Gurus), Spencer P. Jones on
guitar (The Johnnys), Tex Perkins on vocals (Dum Dums), Kim Salmon on guitar and Boris Sujdovic on bass guitar (both ex-The Scientists).

 Except for mainstays, Jones and Perkins, the line-up has changed as the group splintered and reformed several times.

 Their debut album, "The Axeman's Jazz" (July 1984), was the best selling Australian alternative rock album for 1984.

 Their debut single, "Psycho", is a cover version of the Leon Payne original, and was the best selling Australian alternative rock single for that year.

 However the group disbanded by mid-1985 and each member pursued other musical projects.

 They reformed in 1987 and issued a second album, "Sour Mash", in December 1988 on Red Eye Records.

 According to rock music historian, Ian McFarlane, it "virtually redefined the parameters of guitar-based rock'n'roll.
</item 19>

<item 20>
Live at Winterland 1978 (Avengers album)
Live at Winterland 1978 is a live album by the Avengers.

 It was released through online music stores on February 16, 2010.

 The album features a recording of their set on January 14, 1978 at the Winterland Ballroom in San Francisco, CA, when they opened for the Sex Pistols on what
would become the Sex Pistols final show, before reuniting years later.

 The Sex Pistols' set has been released on an album of the same name.

 Songs from this album were previously released on a couple 7" bootlegs titled "Penelope" and "Summer of Hate".
</item 20>
=== END ITEM id=d7fb11e9c52d8376 ===

=== ITEM id=e5af20a318e6ddf7 ===
Gold sentences and facts:
Sentence 0: Adobe Flash Player Original author ( s ) FutureWave Macromedia Developer ( s ) Adobe Systems Initial release 1996 ; 22 years ago ( 1996 ) Stable release ( s ) ( ± ) Windows , macOS , Linux , Chrome OS 28.0. 0.137 / January 9 , 2018 ; 16 days ago ( 2018 - 01 - 09 ) Android 4.0. x 11.1. 115.81 / September 10 , 2013 ; 4 years ago ( 2013 - 09 - 10 ) Android 2. x and 3. x 11.1. 111.73 / September 10 , 2013 ; 4 years ago ( 2013 - 09 - 10 ) Solaris 11.2. 202.223 / March 28 , 2012 ; 5 years ago ( 2012 - 03 - 28 ) Preview release ( s ) ( ± ) Windows , macOS , Linux , Chrome OS 28.0. 0.152 Beta / January 24 , 2018 ; 1 day ago ( 2018 - 01 - 24 ) Written in C++ Operating system Windows , macOS , Linux , Chrome OS , Solaris , BlackBerry Tablet OS , Android , and Pocket PC Platform Web browsers and ActiveX - based software Available in Chinese Simplified , Chinese Traditional , English , French , German , Italian , Japanese , Polish , Russian , Spanish , Korean , and Turkish Type Run - time environment , Media player , and Browser extension License Freeware Website www.adobe.com/products/flashplayer.html
  Fact 0.0: Adobe Flash Player's original authors were FutureWave and Macromedia.
  Fact 0.1: Adobe Flash Player's developer is Adobe Systems.
  Fact 0.2: Adobe Flash Player's initial release was in 1996.
  Fact 0.3: Adobe Flash Player stable release 28.0.0.137 for Windows, macOS, Linux, and Chrome OS was released January 9, 2018.
  Fact 0.4: Adobe Flash Player stable release 11.1.115.81 for Android 4.0.x was released September 10, 2013.
  Fact 0.5: Adobe Flash Player stable release 11.1.111.73 for Android 2.x and 3.x was released September 10, 2013.
  Fact 0.6: Adobe Flash Player stable release 11.2.202.223 for Solaris was released March 28, 2012.
  Fact 0.7: Adobe Flash Player preview release 28.0.0.152 Beta for Windows, macOS, Linux, and Chrome OS was released January 24, 2018.
  Fact 0.8: Adobe Flash Player is written in C++.
  Fact 0.9: Adobe Flash Player runs on Windows, macOS, Linux, Chrome OS, Solaris, BlackBerry Tablet OS, Android, and Pocket PC.
  Fact 0.10: Adobe Flash Player's platform is web browsers and ActiveX-based software.
  Fact 0.11: Adobe Flash Player is available in Chinese Simplified, Chinese Traditional, English, French, German, Italian, Japanese, Polish, Russian, Spanish, Korean, and Turkish.
  Fact 0.12: Adobe Flash Player's type is run-time environment, media player, and browser extension.
  Fact 0.13: Adobe Flash Player is freeware.
  Fact 0.14: Adobe Flash Player's website is www.adobe.com/products/flashplayer.html.
Sentence 1: Availability on desktop operating systems Platform Latest version Browser support Windows XP and later Windows Server 2003 and later 28.0. 0.137 Firefox , Chrome , Chromium , Safari , Opera , Internet Explorer , Microsoft Edge Windows 2000 11.1. 102.55 ? Windows 98 and ME 9.0. 115.0 ? Windows 95 and NT 4 7.0. 14.0 ? Mac OS X 10.6 or later 28.0. 0.137 Firefox , Chrome , Chromium , Safari , Opera Mac OS X 10.5 10.3. 183.90 ? Classic Mac OS , PowerPC 7.0. 14.0 ? Classic Mac OS , 68k 5.0 ? Linux 28.0. 0.137 Firefox , Chrome , Chromium , Opera Solaris 11.2. 202.223 ?
  Fact 1.0: On Windows XP and later and Windows Server 2003 and later, the latest Adobe Flash Player version is 28.0.0.137.
  Fact 1.1: On Windows XP and later and Windows Server 2003 and later, Adobe Flash Player is supported in Firefox, Chrome, Chromium, Safari, Opera, Internet Explorer, and Microsoft Edge.
  Fact 1.2: On Windows 2000, the latest Adobe Flash Player version is 11.1.102.55, marked as uncertain in the source.
  Fact 1.3: On Windows 98 and ME, the latest Adobe Flash Player version is 9.0.115.0, marked as uncertain in the source.
  Fact 1.4: On Windows 95 and NT 4, the latest Adobe Flash Player version is 7.0.14.0, marked as uncertain in the source.
  Fact 1.5: On Mac OS X 10.6 or later, the latest Adobe Flash Player version is 28.0.0.137.
  Fact 1.6: On Mac OS X 10.6 or later, Adobe Flash Player is supported in Firefox, Chrome, Chromium, Safari, and Opera.
  Fact 1.7: On Mac OS X 10.5, the latest Adobe Flash Player version is 10.3.183.90, marked as uncertain in the source.
  Fact 1.8: On Classic Mac OS for PowerPC, the latest Adobe Flash Player version is 7.0.14.0, marked as uncertain in the source.
  Fact 1.9: On Classic Mac OS for 68k, the latest Adobe Flash Player version is 5.0, marked as uncertain in the source.
  Fact 1.10: On Linux, the latest Adobe Flash Player version is 28.0.0.137.
  Fact 1.11: On Linux, Adobe Flash Player is supported in Firefox, Chrome, Chromium, and Opera.
  Fact 1.12: On Solaris, the latest Adobe Flash Player version is 11.2.202.223, marked as uncertain in the source.

Retrieved items:
<item 1>
Adobe Flash Player
Retrieved on March 11 , 2011 . Jump up ^ Symantec Global Internet Threat Report for 2009 , page 40 , `` In 2009 , Symantec documented 321 vulnerabilities
affecting plug - ins for Web browsers ( figure 9 ) . ActiveX technologies were affected by 134 vulnerabilities , which was the highest among the plug - in
technologies examined . Of the remaining technologies , Java SE had 84 vulnerabilities , Adobe Reader had 49 vulnerabilities , QuickTime had 27 vulnerabilities
, and Adobe Flash Player was subject to 23 vulnerabilities . The remaining four vulnerabilities affected extensions for Firefox . '' Jump up ^ `` Adobe Patches
Flash Zero - Day Exploited by Magnitude EK '' . April 7 , 2016 . Retrieved April 25 , 2016 . Jump up ^ `` Security Advisory for Adobe Flash Player '' . April 5
, 2016 . Retrieved April 25 , 2016 . Jump up ^ Update : Premium Features for Flash Player , Adobe AIR and FP Blog Jump up ^ `` Why will Premium Flash Player
Features Kill Flash ? '' . ASVGuy .
</item 1>

<item 2>
Adobe Flash Player
Adobe Systems . November 11 , 2014 . Retrieved January 12 , 2015 . Jump up ^ `` 12 / 9 / 2014 -- Release -- Flash Player 16 '' . Adobe Systems . December 9 ,
2014 . Retrieved January 12 , 2015 . Jump up ^ `` 12 / 3 / 2015 -- Release -- Flash Player 17 '' . Adobe Systems . March 12 , 2014 . Retrieved March 13 , 2015 .
Jump up ^ `` Adobe Security Bulletin '' . Retrieved March 25 , 2017 . Further reading ( edit ) Understanding Flash Player with Adobe Scout -- an article
discussing the internals of the player and the Adobe Scout profiling tool External links ( edit ) Adobe Flash Player Flash Tester ( explains official old
working version check ) Adobe Flash File formats ActionScript ( AS ) Action Message Format ( AMF ) Flash Video ( FLV ) Flash XML Graphics ( FXG ) Local shared
objects ( LSOs ) MXML Flash Movie ( SWF ) Flash Code Library ( SWC ) Software ( list ) Players Adobe AIR Adobe Flash Player OpenFL Gnash Lightspark
</item 2>

<item 3>
Adobe Flash Player
0.11 , codenamed ( Atka ) ) ( November 16 , 2017 ) See also ( edit ) Adobe AIR Adobe Shockwave Apache Flex Microsoft Silverlight References and Notes ( edit ) ^
Jump up to : `` Adobe - Flash Player '' . Adobe.com . Adobe Systems . Retrieved 9 January 2018 . ^ Jump up to : `` Archived Flash Player versions '' . Adobe.com
. Adobe Systems . Retrieved 20 October 2015 . Jump up ^ `` Download Flash Player 28 Beta '' . labs.adobe.com . Adobe Systems . Retrieved 2018 - 01 - 25 . Jump
up ^ `` Adobe Flash Player Download '' . Adobe Systems . Retrieved August 10 , 2016 . Jump up ^ `` Why You Should Ditch Adobe Shockwave '' . Krebs on Security .
May 14 , 2014 . Retrieved February 21 , 2015 . Jump up ^ `` Adobe Flash Runtimes Statistics '' . Adobe Systems Incorporated . Retrieved January 2 , 2013 .
</item 3>

<item 4>
Adobe Flash Player
adobe.com . Retrieved May 18 , 2012 . ^ Jump up to : `` Flash Player and Adobe AIR feature list '' . adobe.com . Retrieved May 9 , 2013 . Jump up ^ `` Flash
Player 12.0. 0.3 '' . Adobe Systems . November 14 , 2013 . Retrieved December 22 , 2013 . Jump up ^ `` Adobe Labs Downloads '' . Adobe . April 22 , 2015 .
Retrieved April 25 , 2015 . Jump up ^ `` Flash Player 13.0. 0.80 '' . Adobe Systems . January 28 , 2014 . Retrieved February 18 , 2014 . Jump up ^ `` 8 / 12 /
2014 -- Release -- Flash Player 14 '' . Adobe Systems . August 12 , 2014 . Retrieved January 12 , 2015 . Jump up ^ `` 11 / 11 / 2014 -- Release -- Flash Player
15 '' . Adobe Systems . November 11 , 2014 .
</item 4>

<item 5>
Adobe Flash Player
0.137 Firefox , Chrome , Chromium , Safari , Opera , Internet Explorer , Microsoft Edge Windows 2000 11.1. 102.55 ? Windows 98 and ME 9.0. 115.0 ? Windows 95
and NT 4 7.0. 14.0 ? Mac OS X 10.6 or later 28.0. 0.137 Firefox , Chrome , Chromium , Safari , Opera Mac OS X 10.5 10.3. 183.90 ? Classic Mac OS , PowerPC 7.0.
14.0 ? Classic Mac OS , 68k 5.0 ? Linux 28.0. 0.137 Firefox , Chrome , Chromium , Opera Solaris 11.2. 202.223 ? Mobile platforms ( edit ) Main article : Adobe
Integrated Runtime In 2011 , Flash Player had emerged as the de facto standard for online video publishing on the desktop , with adaptive bitrate video
streaming , DRM , and fullscreen support .
</item 5>

<item 6>
Adobe Flash Player
183.5 ) ( August 14 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.7 ) ( August 24 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.10 ) ( September
21 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.11 ) ( November 11 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 183.25 ) ( September 18 , 2012 )
Adobe Flash Player 10.3 ( version 10.3. 183.29 ) ( October 8 , 2012 ) Adobe Flash Player 11 ( version 11.0. 1.152 , codenamed Serrano ) ( October 4 , 2011 )
Desktop only Stage 3D accelerated graphics rendering Desktop : Windows ( DirectX 9 ) , OS X ( Intel processor only ) and Linux ( OpenGL 1.3 ) , SwiftShader
fallback Mobile : Android and iOS ( OpenGL ES 2 ) H.
</item 6>

<item 7>
Adobe Flash Player
181.14 , codenamed Wasabi ) ( May 12 , 2011 ) Media measurement ( video analytics for websites ; desktop only ) Acoustic Echo Cancellation ( acoustic echo
cancellation , noise suppression , voice activity detection , automatic compensation for microphone input levels ; desktop only ) Integration with browser
privacy controls for managing local storage ( ClearSiteData NPAPI ) Native control panel Auto - update notification for Mac OS X Last version for Mac OS X 10.5
and Windows 2000 ( unofficially bypassing the XP installer ) Adobe replaced Extended Support Release 10.3 by 11.7 on July 9 , 2013 . Adobe Flash Player 10.3 (
version 10.3. 181.23 ) ( June 5 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 181.26 ) ( June 14 , 2011 ) Adobe Flash Player 10.3 ( version 10.3. 181.34 ) (
June 29 , 2011 ) Adobe Flash Player 10.3 ( version 10.3.
</item 7>

<item 8>
Adobe Flash Player
0.186 , codenamed ( Van Ness Avenue Van Ness ) ) ( December 13 , 2016 ) Adobe Flash Player 24 ( version 24.0. 0.194 ) ( January 10 , 2017 ) Adobe Flash Player
25 ( version 25.0. 0.127 , codenamed Webster ) ( March 14 , 2017 ) Adobe Flash Player 25 ( version 25.0. 0.148 ) ( April 11 , 2017 ) Adobe Flash Player 25 (
version 25.0. 0.163 ) ( April 20 , 2017 ) Adobe Flash Player 26 ( version 26.0. 0.131 , codenamed York ) ( June 13 , 2017 ) Adobe Flash Player 27 ( version
27.0. 0.130 , codenamed Zoe ) ( September 12 , 2017 ) Adobe Flash Player 27 ( version 27.0. 0.159 ) ( October 10 , 2017 ) Adobe Flash Player 28 ( version 28.0.
</item 8>

<item 9>
Adobe Flash Player
Adobe AIR and Adobe Flash Player Team Blog . Adobe . Retrieved February 15 , 2014 . ^ Jump up to : `` Upcoming changes to Flash Player 's extended support
release '' . Adobe . March 5 , 2014 . Retrieved December 17 , 2014 . Jump up ^ `` Upcoming changes to Flash Player 's extended support release '' . Adobe . May
15 , 2015 . Retrieved September 30 , 2015 . Jump up ^ Campbell , Chris ( August 23 , 2016 ) . `` Where can I find the `` Extended Support Release '' of Flash
Player for Windows or Macintosh ? `` . forums.adobe.com . Adobe Systems . ^ Jump up to : Adobe Flash Player Versions , Adobe.com ^ Jump up to : `` Archived
Flash Player versions '' . Adobe . Retrieved February 18 , 2014 . Jump up ^ `` Flash Player 5 '' . System 7 Today . Retrieved October 15 , 2016 .
</item 9>

<item 10>
Adobe Flash Player
pkg Installation Support Adobe Flash Player 12 ( codenamed Jones ) Improved Mac . pkg Installation Support for the work flow and UI Support for Internet
Explorer 11 on Windows 7 Support for Safe Mode in Safari 6.1 and higher 64 - bit PPAPI Flash Player for Google Chrome Graphics : Buffer Usage flag for Stage3D
Adobe Flash Player 13 ( codenamed King ) Supplementary Characters Enhancement Support for Text Field Full Screen video message tweak As of 13 May 2014 this is
the Extended Support Release . Adobe Flash Player 14 ( version 14.0. 0.125 , codenamed ( Lombard Street ( San Francisco ) Lombard ) ) ( June 10 , 2014 ) Stage
3D Standard profile Adobe Flash Player 14 ( version 14.0. 0.145 ) ( July 8 , 2014 ) Adobe Flash Player 14 ( version 14.0. 0.179 ) ( August 12 , 2014 ) Adobe
Flash Player 15 ( version 15.0.
</item 10>

<item 11>
Adobe Flash Player
0.152 Beta / January 24 , 2018 ; 1 day ago ( 2018 - 01 - 24 ) Written in C++ Operating system Windows , macOS , Linux , Chrome OS , Solaris , BlackBerry Tablet
OS , Android , and Pocket PC Platform Web browsers and ActiveX - based software Available in Chinese Simplified , Chinese Traditional , English , French ,
German , Italian , Japanese , Polish , Russian , Spanish , Korean , and Turkish Type Run - time environment , Media player , and Browser extension License
Freeware Website www.adobe.com/products/flashplayer.html Adobe Flash Player ( labeled Shockwave Flash in Internet Explorer and Firefox ) is freeware software
for using content created on the Adobe Flash platform , including viewing multimedia , executing rich Internet applications , and streaming video and audio .
Flash Player can run from a web browser as a browser plug - in or on supported mobile devices . Flash Player was created by Macromedia and has been developed
and distributed by Adobe Systems since Adobe acquired Macromedia . Flash Player runs SWF files that can be created by the Adobe Animate and Adobe Flash
Professional authoring tools , by Adobe Flash Builder or by third party tools such as FlashDevelop .
</item 11>

<item 12>
Adobe Flash Player
The `` projector '' version is a standalone player that can open SWF files directly . On February 22 , 2012 , Adobe announced that it would no longer release
new versions of NPAPI Flash plugins for Linux , although Flash Player 11.2 would continue to receive security updates . In August 2016 Adobe announced that ,
beginning with version 24 , it will resume offering of Flash Player for Linux for other browsers . The Extended Support Release ( ESR ) of Flash Player on macOS
and Windows was a version of Flash Player kept up to date with security updates , but none of the new features or bug fixes available in later versions . It has
been on version 11.7 as of July 9 , 2013 , version 13 as of May 13 , 2014 , and version 18 as of August 11 , 2015 . Adobe has decided to discontinue the ESR
branch and instead focus solely on the standard release as of August 2016 . Availability on desktop operating systems Platform Latest version Browser support
Windows XP and later Windows Server 2003 and later 28.0.
</item 12>

<item 13>
Adobe Flash Player
152.26 , codenamed Spicy ) ( February 8 , 2011 ) Stage Video , a full hardware - accelerated video pipeline Internet Explorer 9 hardware - accelerated rendering
support Custom native mouse cursors Multiple monitor fullscreen support Enhanced subpixel rendering for text Adobe Flash Player 10.2 ( version 10.2. 152.32 ) (
February 28 , 2011 ) Adobe Flash Player 10.2 ( version 10.2. 153.1 ) ( March 21 , 2011 ) Adobe Flash Player 10.2 ( version 10.2. 159.1 ) ( April 15 , 2011 )
Adobe Flash Player 10.3 ( version 10.3.
</item 13>

<item 14>
Adobe Flash Player
Adobe Flash Player - wikipedia Adobe Flash Player Jump to : navigation , search Adobe Flash Player Original author ( s ) FutureWave Macromedia Developer ( s )
Adobe Systems Initial release 1996 ; 22 years ago ( 1996 ) Stable release ( s ) ( ± ) Windows , macOS , Linux , Chrome OS 28.0. 0.137 / January 9 , 2018 ; 16
days ago ( 2018 - 01 - 09 ) Android 4.0. x 11.1. 115.81 / September 10 , 2013 ; 4 years ago ( 2013 - 09 - 10 ) Android 2. x and 3. x 11.1. 111.73 / September 10
, 2013 ; 4 years ago ( 2013 - 09 - 10 ) Solaris 11.2. 202.223 / March 28 , 2012 ; 5 years ago ( 2012 - 03 - 28 ) Preview release ( s ) ( ± ) Windows , macOS ,
Linux , Chrome OS 28.0.
</item 14>

<item 15>
Adobe Flash Player
Adobe applications had become , at least at some point , the most popular client - software targets for attackers during the last quarter of 2009 . The
Kaspersky Security Network published statistics for the third quarter of 2012 showing that 47.5 % of its users were affected by one or more critical
vulnerabilities . The report also highlighted that `` Flash Player vulnerabilities enable cybercriminals to bypass security systems integrated into the
application . '' Steve Jobs criticized the security of Flash Player , noting that `` Symantec recently highlighted Flash for having one of the worst security
records in 2009 '' . Adobe responded by pointing out that `` the Symantec Global Internet Threat Report for 2009 , found that Flash Player had the second lowest
number of vulnerabilities of all Internet technologies listed ( which included both web plug - ins and browsers ) . '' April 7 , 2016 , Adobe released a Flash
Player patch for a zero - day memory corruption vulnerability CVE - 2016 - 1019 that could be used to deliver malware via the Magnitude exploit kit . The
vulnerability could be exploited for remote code execution .
</item 15>

<item 16>
Adobe Flash Player
0.134 , codenamed Octavia ) ( March 12 , 2015 ) Control Panel improvements Installer improvements for Mac Adobe Flash Player 18 ( version 18.0. 0.160 ,
codenamed ( Presidio of San Francisco Presidio ) ) ( June 9 , 2015 ) Contains fixes for Adobe Security Bulletin APSB 15 -- 11 Adobe Flash Player 19 ( version
19.0. 0.185 , codenamed Quint ) ( September 21 , 2015 ) Adobe Flash Player 20 ( version 20.0. 0.228 , codenamed Rankin ) ( December 8 , 2015 ) Adobe Flash
Player 21 ( version 21.0. 0.182 , codenamed Sutter ) ( March 10 , 2016 ) Adobe Flash Player 22 ( version 22.0. 0.192 , codenamed Townsend ) ( June 16 , 2016 )
Adobe Flash Player 23 ( version 23.0. 0.164 , codenamed Underwood ) ( September 13 , 2016 ) Adobe Flash Player 24 ( version 24.0.
</item 16>

<item 17>
Adobe Flash Player
47.0 and Linux 9.0. 48.0 , codenamed Hotblack ) ( June 11 , 2007 ) Security Update Adobe Flash Player 9 Update 3 ( version 9.0. 115.0 , codenamed Moviestar or
Frogstar ) ( December 2007 ) H. 264 AAC ( HE - AAC , AAC Main Profile , and AAC - LC ) New Flash Video file format F4V based on the ISO base media file format (
MPEG - 4 Part 12 ) Support for container formats based on the ISO base media file format Last version for Windows 98 / ME and other platforms Adobe Flash Player
10 ( version 10.0. 12.36 , codenamed Astro ) ( October 15 , 2008 ) New Features 3D object transformations Custom filters via Pixel Bender Advanced text support
Speex audio codec Real Time Media Flow Protocol ( RTMFP ) Dynamic sound generation Vector data type Enhanced Features Larger bitmap support Graphics drawing API
Context menu Hardware acceleration Anti-aliasing engine ( Saffron 3.1 ) Read / write clipboard access WMODE Adobe Flash Player 10 ( version 10.0.
</item 17>

<item 18>
Adobe Flash Player
0.152 , codenamed ( Market Street ( San Francisco ) Market ) ) ( September 9 , 2014 ) Improved support for browser zoom levels Adobe Flash Player 15 ( version
15.0. 0.167 ) ( September 24 , 2014 ) Adobe Flash Player 15 ( version 15.0. 0.223 ) ( November 11 , 2014 ) Adobe Flash Player 15 ( version 15.0. 0.239 ) (
November 25 , 2014 ) Adobe Flash Player 16 ( version 16.0. 0.235 , codenamed Natoma ) ( December 12 , 2014 ) Stage3D -- Standard Constrained Profile PPAPI
Installers for Windows and Mac Adobe Flash Player 16 ( version 16.0. 0.257 ) ( January 13 , 2015 ) Adobe Flash Player 16 ( version 16.0. 0.287 ) ( January 22 ,
2015 ) Adobe Flash Player 17 ( version 17.0.
</item 18>

<item 19>
Adobe Flash Player
Macromedia Flash Player 8 ( version 8.0. 24.0 ) ( April 23 , 2006 ) Adobe Flash Player 9 ( version 9.0. 15.0 , codenamed Zaphod and formerly named Flash Player
8.5 ) ( June 22 , 2006 ) Introduction of ActionScript Virtual Machine 2 ( AVM2 ) with AVM1 retained for compatibility ActionScript 3 ( a superset of ECMAScript
3 ) via AVM2 E4X , which is a new approach to parsing XML Support for binary sockets Support for regular expressions and namespaces AVM2 donated to Mozilla
Foundation as open - source virtual machine named Tamarin Adobe Flash Player 9 Update 1 ( version 9.0. 28.0 , codenamed Marvin ) ( November 9 , 2006 ) Support
for fullscreen mode Adobe Flash Player 9 ( version 9.0. 45.0 ) ( March 27 , 2007 ) Support for Creative Suite 3 . Adobe Flash Player 9 Update 2 ( version Mac /
Windows 9.0. 47.0 and Linux 9.0.
</item 19>

<item 20>
Adobe Flash Player
202.228 ) ( March 28 , 2012 ) Adobe Flash Player 11.2 ( version 11.2. 202.233 ) ( April 12 , 2012 ) Adobe Flash Player 11.2 ( version 11.2. 202.235 , codenamed
Brannan ) ( May 3 , 2012 ) The Windows version offers automatic updater options Dropped support of the browser plug - in for mobile devices ( Android ) .
Android app developers are encouraged to use Adobe Air and Android web developers should switch to HTML5 . Extended support for Flash player 11.2 on Solaris as
it is the last version to be supported . Adobe replaced Extended Support Release 11.2 on Linux with 24.0 on December 13 , 2016 . Adobe Flash Player 11.3 (
version 11.3. 300.257 ) ( June 8 , 2012 ) Adobe Flash Player 11.3 ( version 11.3. 300.262 ) ( June 21 , 2012 ) Adobe Flash Player 11.3 ( version 11.3.
</item 20>
=== END ITEM id=e5af20a318e6ddf7 ===

=== ITEM id=ff1199cdcd90adbc ===
Gold sentences and facts:
Sentence 0: Isaac Asimov ( ; born Isaak Ozimov; January 2, 1920 – April 6, 1992) was a Russian-American writer and professor of biochemistry at Boston University.
  Fact 0.0: Isaac Asimov was born Isaak Ozimov.
  Fact 0.1: Isaac Asimov was born on January 2, 1920.
  Fact 0.2: Isaac Asimov's dates run from January 2, 1920 to April 6, 1992.
  Fact 0.3: Isaac Asimov was a Russian-American writer.
  Fact 0.4: Isaac Asimov was a professor of biochemistry at Boston University.
Sentence 1: Michael Cunningham (born November 6, 1952) is a U.S. novelist and screenwriter.
  Fact 1.0: Michael Cunningham was born on November 6, 1952.
  Fact 1.1: Michael Cunningham is a U.S. novelist.
  Fact 1.2: Michael Cunningham is a U.S. screenwriter.

Retrieved items:
<item 1>
Donald Allen
Donald Merriam Allen (Iowa, 1912 – San Francisco, August 29, 2004) was an influential editor, publisher, and translator of contemporary American literature.

 He is perhaps best known for his project "The New American Poetry 1945-1960" (1960), among the several important anthologies of contemporary American
innovative writing he made available to the public.

 Allen began his working life as a Japanese translator within the US military, serving in WWII.

 After his military service, Allen became an editor at Grove Press, where he worked for sixteen years.

 He was one of the first translators of the Romanian-French Absurdist playwright Eugène Ionesco, and Allen's 1958 volume "Four Plays of Eugène Ionesco" helped
to introduce the playwright to American audiences in the 1960s.
</item 1>

<item 2>
The Last Question
"The Last Question" is a science fiction short story by American writer Isaac Asimov.

 It first appeared in the November 1956 issue of "Science Fiction Quarterly" and was anthologized in the collections "Nine Tomorrows" (1959), "The Best of Isaac
Asimov" (1973), "Robot Dreams" (1986), the retrospective "Opus 100" (1969), and in "Isaac Asimov: The Complete Stories, Vol.

 1" (1990).

 It was Asimov's favorite short story of his own authorship, and is one of a loosely connected series of stories concerning a fictional computer called
Multivac.

 The story overlaps science fiction, theology, and philosophy.
</item 2>

<item 3>
Ender's Game (short story)
"Ender's Game" is a story by Orson Scott Card.

 It first appeared in the August 1977 issue of "Analog" magazine and was later expanded into the novel "Ender's Game".

 Although the foundation of the Ender's Game series, the short story is not properly part of the "Ender's Game" universe, as there are many discrepancies in
continuity.
</item 3>

<item 4>
Walter Cunningham
Ronnie Walter Cunningham (born March 16, 1932), (Col, USMCR, Ret.)

, better known as Walter Cunningham, is a retired American astronaut.

 In 1968, he was a Lunar Module Pilot on the Apollo 7 mission.

 He was NASA's third civilian astronaut (after Neil Armstrong and Elliot See), and has also been a fighter pilot, physicist, entrepreneur, venture capitalist,
author of "The All-American Boys", lecturer, and host of the radio show "Lift-off to Logic".

 Walter Cunningham attended UCLA.
</item 4>

<item 5>
William H. Gass
William Howard Gass (born July 30, 1924) is an American novelist, short-story writer, essayist, critic, and former philosophy professor.

 He has written three novels, three collections of short stories, a collection of novellas, and seven volumes of essays, three of which have won National Book
Critics Circle Award prizes and one of which, "A Temple of Texts" (2006), won the Truman Capote Award for Literary Criticism.

 His 1995 novel "The Tunnel" received the American Book Award.

 His 2013 novel "Middle C" won the 2015 William Dean Howells Medal.
</item 5>

<item 6>
Isaac Asimov
Isaac Asimov ( ; born Isaak Ozimov; January 2, 1920 – April 6, 1992) was a Russian-American writer and professor of biochemistry at Boston University.

 He was known for his works of science fiction and popular science.

 Asimov was a prolific writer, and wrote or edited more than 500 books and an estimated 90,000 letters and postcards. His books have been published in 9 of the
10 major categories of the Dewey Decimal Classification.
</item 6>

<item 7>
Isaac Asimov's Robot City: Odyssey
Isaac Asimov's Robot City: Odyssey is a young adult science fiction novel written in 1987 by Michael P. Kube-McDowell.

 It is part of the series Isaac Asimov's Robot City, inspired by Isaac Asimov's "Robot" series.

 The 1995 computer game Robot City is based on the plot of "Odyssey".
</item 7>

<item 8>
Michael Cunningham
Michael Cunningham (born November 6, 1952) is a U.S. novelist and screenwriter.

 He is best known for his 1998 novel "The Hours", which won the Pulitzer Prize for Fiction and the PEN/Faulkner Award in 1999.

 Cunningham is a senior lecturer of creative writing at Yale University.
</item 8>

<item 9>
Wandering Stars
Wandering Stars is an anthology of Jewish fantasy and science fiction, edited by American writer Jack Dann, originally published by Harper & Row in 1974.

 It represented, according to the book cover, "the first time in science fiction that the Jew - and the richness of his themes and particular points of view --
will appear without a mask."

 In his introduction, "Why Me?"

, Isaac Asimov discussed how many Jewish science fiction writers prior to that time had used gentile pen names in order to get published: "Many of the Jewish
pulp writers, however, used pen names as a matter of sound business.

 A story entitled "War Gods of the Oyster-Men of Deneb" did not carry conviction if it was written by someone named Chaim Itzkowitz."

 He then goes on to discuss the pen names of various Jewish writers included in this book.

 "Wandering Stars" is therefore of historical significance as the first science fiction anthology where Jewish writers openly identified themselves as such.

 It was followed by a second anthology, "More Wandering Stars", also edited by Jack Dann, published by Doubleday in 1981.
</item 9>

<item 10>
Always (short story)
"Always" is a science fiction short story written by Karen Joy Fowler.

 Originally published in the April/May 2007 issue of "Asimov's Science Fiction", it won the 2007 Nebula Award for Best Short Story.

 It is collected in Fowler's "What I Didn't See".
</item 10>

<item 11>
Isaac Asimov's Robot City
Isaac Asimov's Robot City is a series of novels written by various authors and loosely connected to Isaac Asimov's "Robot" series.

 It takes place between "The Robots of Dawn" and "Robots and Empire".

 Each volume is complete in itself, but they form a continuing series.

 The novels were written in response to a writing challenge issued by Asimov to write a series involving the Three Laws of Robotics, which brought about a
collaboration of several authors.

 Asimov provided outlines for stories which filled in the gap between Asimov's own robot stories and his "Foundation" series, explaining the disappearance of
the robots prior to the establishment of the galactic empire. "

Isaac Asimov's Robots and Aliens" followed in this series, with the same protagonists and many other characters.

 The common theme of all books of both series is the interaction between the characters and autonomous cities run and populated by robots (the "robot cities" of
the series title).

 Robot City was also released as a mystery game for the PC in 1995.

 The player takes the role of Derec.
</item 11>

<item 12>
Christopher Evans (author)
Christopher Evans (born 1951 in Tredegar, Wales) is a British science fiction writer and children's author.

 His novels include "Capella's Golden Eyes" (1980), "The Insider" (1981), "Mortal Remains" (1995) and "Ice Tower" (2000).

 He is the co-editor (with Robert Holdstock) of three original SF anthologies, "Other Edens" (1987), "Other Edens II" (1988) and "Other Edens III" (1989).
</item 12>

<item 13>
Orson Scott Card
Orson Scott Card (born August 24, 1951) is an American novelist, critic, public speaker, essayist, and columnist.

 He writes in several genres but is known best for science fiction.

 His novel "Ender's Game" (1985) and its sequel "Speaker for the Dead" (1986) both won Hugo and Nebula Awards, making Card the only author to win both science
fiction's top U.S. prizes in consecutive years.

 A feature film adaptation of "Ender's Game", which Card co-produced, was released in late October 2013 in Europe and on November 1, 2013, in North America.
</item 13>

<item 14>
Witches (anthology)
Witches is an anthology of themed fantasy and science fiction short stories on the subject of witches edited by Isaac Asimov, Martin H. Greenberg and Charles G.
Waugh as the second volume in their Isaac Asimov's Magical Worlds of Fantasy series.

 It was first published in paperback by Signet/New American Library in April 1984.

 It was later gathered together with "Wizards", the first book in the series, into the omnibus hardcover collection "Isaac Asimov's Magical Worlds of Fantasy:
Witches & Wizards" (1985).
</item 14>

<item 15>
Isaac Asimov's Robots and Aliens
Isaac Asimov's Robots and Aliens is a series of novels written by various authors and loosely connected to Isaac Asimov's "Robot" series.

 Each volume is complete in itself, but they form a continuing series.

 The series follows the action of the novels of the "Isaac Asimov's Robot City" series, with the same protagonists Derec and Ariel, and many other characters.

 The plot deals with the Three Laws and encounters between robots and different varieties of alien life.
</item 15>

<item 16>
Wizards (Asimov anthology)
Wizards is an anthology of themed fantasy and science fiction short stories on the subject of wizards edited by Isaac Asimov, Martin H. Greenberg and Charles G.
Waugh.

 The first volume in their Isaac Asimov's Magical Worlds of Fantasy series, it was first published in paperback by Signet/New American Library in October 1983.

 It was later gathered together with "Witches", the second book in the series, into the omnibus hardcover collection "Isaac Asimov's Magical Worlds of Fantasy:
Witches & Wizards" (1985).
</item 16>

<item 17>
Stephen R. Donaldson
Stephen Reeder Donaldson (born May 13, 1947) is an American fantasy, science fiction and mystery novelist, most famous for "The Chronicles of Thomas Covenant",
his ten-novel fantasy series.

 His work is characterized by psychological complexity, conceptual abstractness, moral bleakness, and the use of an arcane vocabulary, and has attracted
critical praise for its "imagination, vivid characterizations, and fast pace".

 He earned his bachelor's degree from The College of Wooster and a Master's degree from Kent State University.

 He currently resides in New Mexico.
</item 17>

<item 18>
Isaac Asimov's Robot City: Perihelion
Isaac Asimov's Robot City: Perihelion is a book written in 1988 by William F. Wu.

 It is part of the series Isaac Asimov's Robot City, which was inspired by Isaac Asimov's "Robot" series.
</item 18>

<item 19>
Jason Sizemore
Jason Sizemore is an American writer and editor based in Lexington, Kentucky.

 He is the owner and managing editor of Apex Publications.

 He was born in Big Creek, KY (pop.

 400).

 He was the editor and publisher of "Apex Digest", a quarterly science fiction and horror digest that ran for 12 issues between 2005 and 2008.

 As the publisher/managing editor of "Apex Magazine", he was nominated for the Hugo Award in the semiprozine category in 2012, 2013 and 2014.

 As a writer he has published several stories in genre magazines.

 His first short story collection, "Irredeemable", was published in April, 2014.
</item 19>

<item 20>
Isaac Asimov's Magical Worlds of Fantasy
Isaac Asimov's Magical Worlds of Fantasy is a series of twelve themed paperback fantasy and science fiction anthologies edited by Isaac Asimov, Martin H.
Greenberg and Charles G. Waugh, a companion set to the ten volume "Isaac Asimov's Wonderful Worlds of Science Fiction", produced by the same editors.

 It was published by Signet/New American Library from 1983 to 1991.

 Volumes 1 and 2 were also issued in hardcover in an omnibus collection titled "Isaac Asimov's Magical Worlds of Fantasy: Witches & Wizards".
</item 20>
=== END ITEM id=ff1199cdcd90adbc ===

=== ITEM id=cbf0cec2e2d951aa ===
Gold sentences and facts:
Sentence 0: Human fertilization is the union of a human egg and sperm , usually occurring in the ampulla of the fallopian tube . The result of this union is the production of a zygote cell , or fertilized egg , initiating prenatal development . Scientists discovered the dynamics of human fertilization in the nineteenth century .
  Fact 0.0: Human fertilization is the union of a human egg and sperm.
  Fact 0.1: Human fertilization usually occurs in the ampulla of the fallopian tube.
  Fact 0.2: The result of the union of a human egg and sperm is a zygote cell, also called a fertilized egg.
  Fact 0.3: The union of a human egg and sperm initiates prenatal development.
  Fact 0.4: Scientists discovered the dynamics of human fertilization in the nineteenth century.
Sentence 1: The process of fertilization involves a sperm fusing with an ovum . The most common sequence begins with ejaculation during copulation , follows with ovulation , and finishes with fertilization . Various exceptions to this sequence are possible , including artificial insemination , in vitro fertilization , external ejaculation without copulation , or copulation shortly after ovulation . Upon encountering the secondary oocyte , the acrosome of the sperm produces enzymes which allow it to burrow through the outer jelly coat of the egg . The sperm plasma then fuses with the egg 's plasma membrane , the sperm head disconnects from its flagellum and the egg travels down the Fallopian tube to reach the uterus .
  Fact 1.0: The process of fertilization involves a sperm fusing with an ovum.
  Fact 1.1: The most common sequence of fertilization begins with ejaculation during copulation.
  Fact 1.2: The most common sequence of fertilization is followed by ovulation.
  Fact 1.3: The most common sequence of fertilization finishes with fertilization.
  Fact 1.4: Various exceptions to the most common sequence of fertilization are possible.
  Fact 1.5: One exception to the sequence of fertilization is artificial insemination.
  Fact 1.6: One exception to the sequence of fertilization is in vitro fertilization.
  Fact 1.7: One exception to the sequence of fertilization is external ejaculation without copulation.
  Fact 1.8: One exception to the sequence of fertilization is copulation shortly after ovulation.
  Fact 1.9: Upon encountering the secondary oocyte, the acrosome of the sperm produces enzymes.
  Fact 1.10: The enzymes from the acrosome of the sperm allow the sperm to burrow through the outer jelly coat of the egg.
  Fact 1.11: The sperm plasma fuses with the egg's plasma membrane.
  Fact 1.12: The sperm head disconnects from its flagellum.
  Fact 1.13: The egg travels down the Fallopian tube to reach the uterus.

Retrieved items:
<item 1>
Human fertilization
Human fertilization - wikipedia Human fertilization Jump to : navigation , search Part of a series on Human growth and development Stages Human embryogenesis
Fetus Infant Toddler Early childhood Child Preadolescence Adolescence Adult Middle age Old age Biological milestones Fertilization Childbirth Walking Language
acquisition Puberty Menopause Ageing Death Development and psychology Pre - and perinatal Infant and child Adolescent Youth Young adult Adult Maturity
Developmental stage theories Attachment Ecological Psychosocial Psychosexual development Moral Cognitive Cultural - historical Evolutionary Human body portal
The acrosome reaction for a sea urchin , a similar process . Note that the picture shows several stages of one and the same spermatozoon - only one penetrates
the ovum Illustration depicting ovulation and fertilization . Human fertilization is the union of a human egg and sperm , usually occurring in the ampulla of
the fallopian tube . The result of this union is the production of a zygote cell , or fertilized egg , initiating prenatal development . Scientists discovered
the dynamics of human fertilization in the nineteenth century . The process of fertilization involves a sperm fusing with an ovum .
</item 1>

<item 2>
Freshly ejaculated sperm must undergo capacitation in the female reproductive tract, gaining motility and membrane changes that prepare it for the acrosome
reaction. After binding the egg’s corona radiata, sperm bind ZP3 in the zona pellucida, triggering enzyme release to penetrate it. Some sperm react prematurely,
possibly aiding related sperm. Once sperm pass through, the egg releases cortical granules that modify and harden the zona pellucida, blocking further sperm and
preventing fertil
</item 2>

<item 3>
Human fertilization
Fusion ( edit ) Fertilization and implantation in humans . After the sperm enters the cytoplasm of the oocyte ( also called ovocyte ) , the tail and the outer
coating of the sperm disintegrate and the cortical reaction takes place , preventing other sperm from fertilizing the same egg . The oocyte now undergoes its
second meiotic division producing the haploid ovum and releasing a polar body . The sperm nucleus then fuses with the ovum , enabling fusion of their genetic
material . Cell membranes ( edit ) The fusion of cell membranes of the secondary oocyte and sperm takes place . Transformations ( edit ) In preparation for the
fusion of their genetic material both the oocyte and the sperm undergo transformations as a reaction to the fusion of cell membranes . The oocyte completes its
second meiotic division . This results in a mature ovum . The nucleus of the oocyte is called a pronucleus in this process , to distinguish it from the nuclei
that are the result of fertilization . The sperm 's tail and mitochondria degenerate with the formation of the male pronucleus . This is why all mitochondria in
humans are of maternal origin .
</item 3>

<item 4>
Oogenesis forms haploid ova from diploid primary oocytes, while spermatogenesis forms haploid spermatozoa from diploid primary spermatocytes; both involve
meiosis and recombination. Offspring’s diploid somatic cells inherit chromosome sets from both parents, while gametes may carry recombined or mutated DNA. In
humans, ova normally carry X and sperm carry X or Y, determining genetic sex; in birds, the ovum determines sex via the ZW system.
</item 4>

<item 5>
Gamete
Oogenesis is the process of female gamete formation in animals . This process involves meiosis ( including meiotic recombination ) occurring in the diploid
primary oocyte to produce the haploid ovum ( gamete ) . Spermatogenesis is the process of male gamete formation in animals . This process also involves meiosis
( including meiotic recombination ) occurring in the diploid primary spermatocyte to produce the haploid spermatozoon ( gamete ) . Contents ( hide ) 1
Dissimilarity 2 Sex determination in humans and birds 3 Artificial gametes 4 Plants 5 Notes and references Dissimilarity ( edit ) In contrast to a gamete , the
diploid somatic cells of an individual contain one copy of the chromosome set from the sperm and one copy of the chromosome set from the egg cell ; that is ,
the cells of the offspring have genes expressing characteristics of both the father and the mother . A gamete 's chromosomes are not exact duplicates of either
of the sets of chromosomes carried in the diploid chromosomes , and often undergo random mutations resulting in modified DNA ( and subsequently , new proteins
and phenotypes ) .
</item 5>

<item 6>
A gamete is a haploid reproductive cell produced by organisms that reproduce sexually. During fertilization, it fuses with another haploid cell to form a new
organism. Sperm and ova are examples of gametes.
</item 6>

<item 7>
Human fertilization usually follows ejaculation and ovulation, though assisted or other sequences are possible. Sperm enzymes penetrate the egg’s corona radiata
and outer coat; sperm and egg membranes then fuse. The sperm head enters, while the egg forms a perivitelline membrane that blocks additional sperm. Fusion of
the sperm and egg nuclei creates a diploid zygote. In IVF, fertilization occurs outside the womb.
</item 7>

<item 8>
Gamete
When mature the haploid ovule produces the female gamete which are ready for fertilization . The male haploid is pollen and is produced by the anther , when
pollen lands on a mature stigma of a flower it grows a pollen tube down into the flower . The haploid pollen then produces sperm by mitosis and releases them
for fertilization . Notes and references ( edit ) Jump up ^ `` gamete '' . Online Etymology Dictionary . Jump up ^ Marshall , A.M. 1893 . Vertebrate embryology
: a text - book for students and practitioners . GP Putnam 's Sons . Jump up ^ Yeung , C. , M. Anapolski , M. Depenbusch , M. Zitzmann , and T. Cooper . 2003 .
`` Human sperm volume regulation . Response to physiological changes in osmolality , channel blockers and potential sperm osmolytes . '' Human Reproduction 18 :
1029 . ^ Jump up to : Jay Phelan ( 30 April 2009 ) . What Is Life ? : A Guide to Biology W / Prep - U . Macmillan . pp.
</item 8>

<item 9>
Gametes are haploid reproductive cells, usually made by meiosis: eggs and sperm in animals, with sex-determination patterns varying among species. Oogenesis and
spermatogenesis involve recombination; fertilization typically occurs in the fallopian tube, where capacitated sperm penetrate the egg’s coats. The egg blocks
additional sperm, completes meiosis, and combines its chromosomes with the sperm’s to form a diploid zygote; mitochondria are maternally inherited.
Superfecundation fertil
</item 9>

<item 10>
Human fertilization
This possibility has been investigated by computer simulations of the fertilization process . See also ( edit ) Spontaneous conception , the unassisted
conception of a subsequent child after prior use of assisted reproductive technology References ( edit ) Jump up ^ Garrison , Fielding . An Introduction to the
History of Medicine , pages 566 - 567 ( Saunders 1921 ) . Jump up ^ `` Archived copy '' . Archived from the original on 2011 - 12 - 22 . Retrieved 2016 - 01 -
24 . Jump up ^ http://www.americanpregnancy.org/preventingpregnancy/pregnancyfaqmyths.html Jump up ^ Lawyers Guide to Forensic Medicine SBN 978 - 1 - 85941 -
159 - 9 By Bernard Knight - Page 188 `` Pregnancy is well known to occur from such external ejaculation ... '' Jump up ^ `` Fertilization of the Ovum '' . Gray
's Anatomy . Retrieved 2010 - 10 - 16 . Jump up ^ `` Fertilization '' . Retrieved 28 July 2010 .
</item 10>

<item 11>
Human fertilization
As a population , sperm cells have on average 50 % genome similarity so the premature acrosomal reactions aid fertilization by a member of the same cohort . It
may be regarded as a mechanism of kin selection . Recent studies have shown that the egg is not passive during this process . Cortical reaction ( edit ) Once
the sperm cells find their way past the zona pellucida , the cortical reaction occurs . Cortical granules inside the secondary oocyte fuse with the plasma
membrane of the cell , causing enzymes inside these granules to be expelled by exocytosis to the zona pellucida . This in turn causes the glyco - proteins in
the zona pellucida to cross-link with each other -- i.e. the enzymes cause the ZP2 to hydrolyse into ZP2f -- making the whole matrix hard and impermeable to
sperm . This prevents fertilization of an egg by more than one sperm . The cortical reaction and acrosome reaction are both essential to ensure that only one
sperm will fertilize an egg . Fusion ( edit ) Fertilization and implantation in humans .
</item 11>

<item 12>
Human fertilization
Each of the two daughter cells resulting from that mitosis has one replica of each chromatid that was replicated in the previous stage . Thus , they are
genetically identical . Fertilization age ( edit ) Fertilization is the event most commonly used to mark the zero point in descriptions of prenatal development
of the embryo or fetus . The resultant age is known as fertilization age , fertilizational age , embryonic age , fetal age or ( intrauterine ) developmental (
IUD ) age . Gestational age , in contrast , takes the beginning of the last menstrual period ( LMP ) as the zero point . By convention , gestational age is
calculated by adding 14 days to fertilization age and vice versa . In fact , however , fertilization usually occurs within a day of ovulation , which , in turn
, occurs on average 14.6 days after the beginning of the preceding menstruation ( LMP ) . There is also considerable variability in this interval , with a 95 %
prediction interval of the ovulation of 9 to 20 days after menstruation even for an average woman who has a mean LMP - to - ovulation time of 14.6 .
</item 12>

<item 13>
Human fertilization
1 Cortical reaction 2 Fusion 2.1 Cell membranes 2.2 Transformations 2.3 Replication 2.4 Mitosis 3 Fertilization age 4 Diseases 5 See also 6 References 7
External links Anatomy ( edit ) Corona radiata ( edit ) The sperm binds through the corona radiata , a layer of follicle cells on the outside of the secondary
oocyte . Fertilization occurs when the nucleus of both a sperm and an egg fuse to form a diploid cell , known as zygote . The successful fusion of gametes forms
a new organism . Cone of attraction and perivitelline membrane ( edit ) Where the spermatozoon is about to pierce , the yolk ( ooplasm ) is drawn out into a
conical elevation , termed the cone of attraction or reception cone . Once the spermatozoon has entered , the peripheral portion of the yolk changes into a
membrane , the perivitelline membrane , which prevents the passage of additional spermatozoa .
</item 13>

<item 14>
After sperm entry, the cortical reaction blocks additional sperm, and the oocyte completes meiosis II, forming a mature ovum and polar body. The sperm tail and
mitochondria degenerate; the male and female pronuclei replicate DNA and move together. Their membranes dissolve, and a mitotic spindle brings the 23
chromosomes from each parent together during the zygote’s first mitosis. Human mitochondria are therefore maternally inherited, though sperm RNA may affect
embryonic development and offspring traits
</item 14>

<item 15>
Superfecundation occurs when two or more eggs released in one menstrual cycle are fertilized by sperm from separate acts of intercourse or artificial
insemination. If the sperm come from different fathers, the fraternal twins are genetic half-siblings; if from the same father, they are ordinary fraternal
twins. Eggs remain fertilizable for 12–48 hours, while sperm can survive up to five days. Heteropaternal superfecundation is common in some animals but rare in
humans;
</item 15>

<item 16>
Human fertilization occurs when a sperm fuses with an egg, usually in the ampulla of the fallopian tube. This union creates a zygote and begins prenatal
development. Scientists investigated the process in the nineteenth century; related research examines sperm–egg interactions and fertilization mechanisms.
</item 16>

<item 17>
Human fertilization
The process of fertilization involves a sperm fusing with an ovum . The most common sequence begins with ejaculation during copulation , follows with ovulation
, and finishes with fertilization . Various exceptions to this sequence are possible , including artificial insemination , in vitro fertilization , external
ejaculation without copulation , or copulation shortly after ovulation . Upon encountering the secondary oocyte , the acrosome of the sperm produces enzymes
which allow it to burrow through the outer jelly coat of the egg . The sperm plasma then fuses with the egg 's plasma membrane , the sperm head disconnects from
its flagellum and the egg travels down the Fallopian tube to reach the uterus . In vitro fertilization ( IVF ) is a process by which egg cells are fertilized by
sperm outside the womb , in vitro . Contents ( hide ) 1 Anatomy 1.1 Corona radiata 1.2 Cone of attraction and perivitelline membrane 1.3 Sperm preparation 1.4
Zona pellucida 1.4.
</item 17>

<item 18>
Human fertilization
This is why all mitochondria in humans are of maternal origin . Still , a considerable amount of RNA from the sperm is delivered to the resulting embryo and
likely influences embryo development and the phenotype of the offspring . Replication ( edit ) The pronuclei migrate toward the center of the oocyte , rapidly
replicating their DNA as they do so to prepare the zygote for its first mitotic division . Mitosis ( edit ) Usually 23 chromosomes from spermatozoon and 23
chromosomes from egg cell fuse ( half of spermatozoons carry X chromosome and the other half Y chromosome ) . Their membranes dissolve , leaving no barriers
between the male and female chromosomes . During this dissolution , a mitotic spindle forms between them . The spindle captures the chromosomes before they
disperse in the egg cytoplasm . Upon subsequently undergoing mitosis ( which includes pulling of chromatids towards centrioles in anaphase ) the cell gathers
genetic material from the male and female together . Thus , the first mitosis of the union of sperm and oocyte is the actual fusion of their chromosomes .
</item 18>

<item 19>
Human fertilization
Jump up ^ `` Fertilization '' . Retrieved 28 July 2010 . Jump up ^ Angier , Natalie ( 2007 - 06 - 12 ) . `` Sleek , Fast and Focused : The Cells That Make Dad
Dad '' . The New York Times . Jump up ^ Suzanne Wymelenberg , Science and Babies , National Academy Press , page 17 Jump up ^ Richard E. Jones and Kristin H.
Lopez , Human Reproductive Biology , Third Edition , Elsevier , 2006 , page 238 Jump up ^ `` Fertilization : The Cortical Reaction '' . Boundless . Boundless .
Retrieved 14 March 2013 . Jump up ^ Jodar , M. ; Selvaraju , S. ; Sendler , E. ; Diamond , M.P. ; Krawetz , S.A. ; for the Reproductive Medicine Networks ( 2013
) . `` The presence , role and clinical use of spermatozoal RNAs '' . Human Reproduction Update. 19 ( 6 ) : 604 -- 624 .
</item 19>

<item 20>
Human fertilization
Sperm preparation ( edit ) Further information : Acrosome reaction At the beginning of the process , the sperm undergoes a series of changes , as freshly
ejaculated sperm is unable or poorly able to fertilize . The sperm must undergo capacitation in the female 's reproductive tract over several hours , which
increases its motility and destabilizes its membrane , preparing it for the acrosome reaction , the enzymatic penetration of the egg 's tough membrane , the
zona pellucida , which surrounds the oocyte . Zona pellucida ( edit ) After binding to the corona radiata the sperm reaches the zona pellucida , which is an
extra-cellular matrix of glycoproteins . A special complementary molecule on the surface of the sperm head binds to a ZP3 glycoprotein in the zona pellucida .
This binding triggers the acrosome to burst , releasing enzymes that help the sperm get through the zona pellucida . Some sperm cells consume their acrosome
prematurely on the surface of the egg cell , facilitating the penetration by other sperm cells .
</item 20>
=== END ITEM id=cbf0cec2e2d951aa ===
