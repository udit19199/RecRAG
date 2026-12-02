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

This file has 5 items.

=== ITEM id=7129c828d20570a7 ===
Gold sentences and facts:
Sentence 0: `` The Joker '' Cover of the 1973 single Single by Steve Miller Band from the album The Joker B - side `` ' see track listings ' '' Released October 1973 Format 7 '' Single , 12 '' single , Cassette single ( Original Releases ) , CD single and Digital download ( Post Releases ) . Genre Rock , blues rock , southern rock Length 4 : 26 ( Album version ) ; 3 : 35 ( 7 '' version / Radio edit ) and 6 : 20 ( Extended version ) Label Capitol Records ; EMI - Odeon ; London Records , Parlophone Records , EMI Bovema , Odeon Records . Songwriter ( s ) Eddie Curtis , Ahmet Ertegün , Steve Miller Producer ( s ) Steve Miller Steve Miller Band singles chronology `` Fandango '' ( 1972 ) `` The Joker '' ( 1973 ) `` Your Cash Ai n't Nothin ' But Trash '' ( 1974 ) `` Fandango '' ( 1972 ) `` The Joker '' ( 1973 ) `` Your Cash Ai n't Nothin ' But Trash '' ( 1974 ) `` Take the Money and Run '' / `` The Joker '' ( 1983 , double A-side , live ) Cover of the 1983 live single Steve Miller Band singles chronology `` Living in the U.S.A. '' ( live ) ( 1983 ) String Module Error : Match not found1983 `` Take the Money and Run '' ( live ) / `` The Joker '' ( live ) ( 1983 ) String Module Error : Match not found1983 `` Shangri - La '' ( 1984 ) Shangri - La1984 `` The Joker '' ( 1990 , reissue ) Cover of the 1990 reissue Steve Miller Band singles chronology `` Ya Ya '' ( 1988 ) Ya Ya1988 `` The Joker '' ( 1990 ) The Joker1990 `` Wide River '' ( 1993 ) Wide River1993
  Fact 0.0: The Joker's 1973 single was released in October 1973 by Steve Miller Band.
  Fact 0.1: The 1973 single 'The Joker' is from the album The Joker.
  Fact 0.2: The Joker single was released in 7-inch single, 12-inch single, and cassette single formats (original releases).
  Fact 0.3: The Joker single was released as a CD single and digital download (later releases).
  Fact 0.4: The Joker single's genres are rock, blues rock, and southern rock.
  Fact 0.5: The Joker single's album version is 4:26 long.
  Fact 0.6: The Joker single's 7-inch version / radio edit is 3:35 long.
  Fact 0.7: The Joker single's extended version is 6:20 long.
  Fact 0.8: The Joker single's label is Capitol Records.
  Fact 0.9: The Joker single was also issued on EMI-Odeon, London Records, Parlophone Records, EMI Bovema, and Odeon Records labels.
  Fact 0.10: The Joker single's songwriters are Eddie Curtis, Ahmet Ertegün, and Steve Miller.
  Fact 0.11: The Joker single's producer is Steve Miller.
  Fact 0.12: The Joker single is a cover of a 1973 single.
  Fact 0.13: Steve Miller Band singles chronology includes 'Fandango' (1972), 'The Joker' (1973), and 'Your Cash Ain't Nothin' But Trash' (1974).
  Fact 0.14: 'Take the Money and Run' / 'The Joker' (1983) was a double A-side live single by Steve Miller Band.
  Fact 0.15: 'The Joker' (1983) live single is a cover of the 1983 live single.
  Fact 0.16: Steve Miller Band singles chronology includes 'Living in the U.S.A.' (live) (1983).
  Fact 0.17: Steve Miller Band singles chronology includes 'Take the Money and Run' (live) / 'The Joker' (live) (1983).
  Fact 0.18: Steve Miller Band singles chronology includes 'Shangri-La' (1984).
  Fact 0.19: Steve Miller Band singles chronology includes 'The Joker' (1990, reissue), a cover of the 1990 reissue.
  Fact 0.20: Steve Miller Band singles chronology includes 'Ya Ya' (1988).
  Fact 0.21: Steve Miller Band singles chronology includes 'The Joker' (1990).
  Fact 0.22: Steve Miller Band singles chronology includes 'Wide River' (1993).
Sentence 1: `` The Joker '' is a song by the Steve Miller Band from their 1973 album The Joker . It is one of two Steve Miller Band songs that feature the nonce word `` pompatus '' . The song topped the US Billboard Hot 100 in early 1974 .
  Fact 1.0: 'The Joker' is a song by the Steve Miller Band.
  Fact 1.1: 'The Joker' is from the Steve Miller Band's 1973 album The Joker.
  Fact 1.2: 'The Joker' is one of two Steve Miller Band songs that feature the nonce word 'pompatus'.
  Fact 1.3: 'The Joker' topped the US Billboard Hot 100 in early 1974.

Retrieved items:
<item 1>
The Joker (Steve Miller Band song)
Darkbuster covered the song as `` Space Cowboy '' on their album 22 Songs You 'll Never Want to Hear Again ! ( 1999 ) . Twiztid recorded a cover of the song ,
which appeared on their 2004 compilation Cryptic Collection Vol. 3 . In 2006 , Jason Mraz covered the song for the soundtrack to the film Happy Feet . This
recording was produced by Josh Deutsch and John Powell . On the soundtrack album Happy Feet : Music from the Motion Picture , the song is mashed up with ``
Everything I Own '' , recorded by Chrissie Hynde . In 2013 , The Voice Australia finalist , Danny Ross covered the song on his debut album , As The Crows Flies
. In 2014 , Ace Frehley covered the song on his album Space Invader Live cover performances ( edit ) The song was covered live by The Smashing Pumpkins in 1992
, and the recording can be found on the Mashed Potatoes box set . Kurt Elling performed live during a concert in the Czech Republic in 2006 .
</item 1>

<item 2>
The Joker (Steve Miller Band song)
Songwriter ( s ) Eddie Curtis , Ahmet Ertegün , Steve Miller Producer ( s ) Steve Miller Steve Miller Band singles chronology `` Fandango '' ( 1972 ) `` The
Joker '' ( 1973 ) `` Your Cash Ai n't Nothin ' But Trash '' ( 1974 ) `` Fandango '' ( 1972 ) `` The Joker '' ( 1973 ) `` Your Cash Ai n't Nothin ' But Trash ''
( 1974 ) `` Take the Money and Run '' / `` The Joker '' ( 1983 , double A-side , live ) Cover of the 1983 live single Steve Miller Band singles chronology ``
Living in the U.S.A. ''
</item 2>

<item 3>
The Joker (Steve Miller Band song)
Jump up ^ `` irishcharts.ie search results '' . Retrieved October 5 , 2009 . ^ Jump up to : `` charts.org.nz - Steve Miller Band - The Joker '' . Retrieved
October 5 , 2009 . ^ Jump up to : `` dutchcharts.nl - Steve Miller Band - The Joker '' ( in Dutch ) . Retrieved October 5 , 2009 . ^ Jump up to : `` Nederlandse
Top 40 - Week 44 , 1990 '' ( in Dutch ) . Retrieved October 5 , 2009 . Jump up ^ ' In Steve Miller 's `` The Joker , '' what is `` the pompatus of love '' ? '
Jump up ^ `` S03E06 '' . Never Mind the Buzzcocks . BBC2 . Jump up ^ Swedish certifications Ifpi.se Archived 2012 - 05 - 21 at the Wayback Machine .
</item 3>

<item 4>
The Joker (Steve Miller Band song)
`` Eat , Sleep , Rave , Repeat '' Video releases Big Beach Boutique II -- The Movie The Greatest Hits -- Why Make Videos Related articles The Housemartins Beats
International Pizzaman Freak Power The Brighton Port Authority Retrieved from ``
https://en.wikipedia.org/w/index.php?title=The_Joker_(Steve_Miller_Band_song)&oldid=822314267 '' Categories : 1973 songs 1973 singles 1974 singles 1990 singles
2007 singles Steve Miller Band songs Fatboy Slim songs Tim McGraw songs Billboard Hot 100 number - one singles Irish Singles Chart number - one singles Dutch
Top 40 number - one singles Number - one singles in New Zealand UK Singles Chart number - one singles Songs written by Steve Miller ( musician ) Songs written
by Ahmet Ertegun Songs written by Eddie Curtis Capitol Records singles Warner Bros.
</item 4>

<item 5>
The Joker (Steve Miller Band song)
The song topped the US Billboard Hot 100 in early 1974 . More than 16 years later , in September 1990 , it reached number one in the UK Singles Chart for two
weeks after being used in `` Great Deal '' , a Hugh Johnson - directed television advertisement for Levi 's , thus holding the record for the longest gap
between transatlantic chart - toppers . This reissue of `` The Joker '' also topped the Irish Singles Chart , the New Zealand RIANZ Singles Chart , the Dutch
Nationale Top 100 and the Dutch Top 40 . The first line of the lyrics is a reference to the song `` Space Cowboy '' from Miller 's Brave New World album .
Following lines refer to two other songs : `` Gangster of Love '' from Sailor and `` Enter Maurice '' from Recall the Beginning ... A Journey from Eden .
</item 5>

<item 6>
The Joker (Steve Miller Band song)
lang , Craig Street k.d. lang singles chronology `` Sexuality '' ( 1996 ) `` The Joker '' ( 1997 ) `` Theme from the Valley of the Dolls '' ( 1997 ) ``
Sexuality '' ( 1996 ) `` The Joker '' ( 1997 ) `` Theme from the Valley of the Dolls '' ( 1997 ) `` The Joker '' Single by Fatboy Slim from the album
Palookaville Released February 28 , 2005 ( 2005 - 02 - 28 ) Recorded Genre Big beat Label Astralwerks , Skint Songwriter ( s ) Eddie Curtis , Ahmet Ertegün ,
Steve Miller Producer ( s ) Fatboy Slim , Simon Thornton Fatboy Slim singles chronology `` Wonderful Night '' ( 2004 ) `` The Joker '' ( 2005 ) `` Do n't Let
the Man Get You Down '' ( 2005 ) `` Wonderful Night '' ( 2004 ) `` The Joker '' ( 2005 ) `` Do n't Let the Man Get You Down '' ( 2005 ) Alternative cover Remix
single Covers ( edit ) k.d.
</item 6>

<item 7>
The Joker (Steve Miller Band song)
Retrieved October 6 , 2009 . Jump up ^ `` The Irish Charts - search result '' . Retrieved May 16 , 2016 . Jump up ^ `` norwegiancharts.com - Steve Miller Band -
The Joker '' . Retrieved October 6 , 2009 . Jump up ^ `` swedishcharts.com - Steve Miller Band - The Joker '' . Retrieved October 6 , 2009 . Jump up ^ `` Steve
Miller Band - The Joker - hitparade.ch '' ( in German ) . Retrieved October 6 , 2009 . Jump up ^ `` End of Year Charts 1991 '' . Recorded Music NZ . Retrieved
December 3 , 2017 . Jump up ^ `` Chart Stats - Fatboy Slim - The Joker '' . Retrieved October 13 , 2009 . Jump up ^ `` Smashing Pumpkins dot com '' . Retrieved
September 28 , 2009 . Jump up ^ `` The Howard Stern Radio Show '' . New York . 17 Apr 2013 . Sirius XM Satellite Radio . Howard 100 .
</item 7>

<item 8>
The Joker (Steve Miller Band song)
1990 ( two weeks ) Succeeded by `` Show Me Heaven '' by Maria McKee Preceded by `` Trippin ' '' by Push Push New Zealand RIANZ number - one single May 10 , 1991
( one week ) Succeeded by `` Trippin ' '' by Push Push Cover versions ( edit ) `` The Joker '' Single by k.d. lang from the album Drag Released Length 4 : 44
Label Warner Bros . Songwriter ( s ) Eddie Curtis , Ahmet Ertegün , Steve Miller Producer ( s ) k.d. lang , Craig Street k.d.
</item 8>

<item 9>
The Joker (Steve Miller Band song)
Luke Bryan often performs the song near the end of his concerts . Sampling ( edit ) `` The Joker '' was sampled in the song `` Summer and Lightning '' by
Electric Light Orchestra from their 1977 album , Out of the Blue . `` The Joker '' serves as the outline of the song `` So Cal Loco ( Party Like a Rockstar ) ''
by Sprung Monkey which appeared in the film Dude , Where 's My Car ? . It was also sampled on the original Def American Records release of the Geto Boys ' song
`` Gangster of Love '' from their 1989 album , Grip It ! On That Other Level . The sample , presumably unauthorized , was replaced with Lynyrd Skynyrd 's ``
Sweet Home Alabama '' on later pressings of the album . The song `` Hudson Dragonfly '' by Jackie - O Motherfucker , from the album , America Mystica ( 2006 ) ,
contains a sample of `` The Joker '' . The song `` Angel '' by Shaggy , from the album Hot Shot ( 2000 ) , samples the bass line of `` The Joker '' .
</item 9>

<item 10>
The Joker (Steve Miller Band song)
Baby Halfway Between the Gutter and the Stars Palookaville Live albums On the Floor at the Boutique Live on Brighton Beach Big Beach Boutique II Soundtrack
albums Here Lies Love Compilation albums The Fatboy Slim / Norman Cook Collection The Greatest Hits -- Why Try Harder Late Night Tales : Fatboy Slim EPs My Game
Illuminati Camber Sands The Pimp Singles `` Everybody Needs a 303 '' `` Going Out of My Head '' `` Everybody Loves a Carnival '' `` The Rockafeller Skank '' ``
Gangster Trippin '' `` Praise You '' `` Right Here , Right Now '' `` Sunset ( Bird of Prey ) '' `` Demons '' `` Star 69 '' / `` Weapon of Choice '' `` Song for
Shelter '' / `` Ya Mama '' `` Drop the Hate '' `` Retox '' `` Talkin ' bout My Baby '' `` Slash Dot Dash '' `` Wonderful Night '' `` The Joker '' `` Do n't Let
the Man Get You Down '' `` That Old Pair of Jeans '' `` Champion Sound '' `` Radioactivity '' `` Are We Having Fun Yet ? ''
</item 10>

<item 11>
The Joker (Steve Miller Band song)
Contents ( hide ) 1 Inspiration and writing 2 Formats and track listings 3 Personnel 4 Certifications 5 Charts 5.1 Weekly charts 5.2 Year - end charts 6 Cover
versions 6.1 Covers 6.2 Album tracks 6.3 Live cover performances 6.4 Sampling 7 In popular culture 8 References and footnotes 9 External links Inspiration and
writing ( edit ) During the song , Steve Miller references The Clovers ' 1954 song `` Lovey Dovey '' when he sings `` You 're the cutest thing that I ever did
see / Really love your peaches , wan na shake your tree / Lovey dovey , lovey dovey , lovey dovey all the time '' . The song is noted for its wolf whistle
played on a slide guitar after the `` lovey dovey '' parts and the `` some people call me Maurice '' part . The line `` some people call me Maurice / ' Cause I
speak of the pompatus of love '' was written after Miller heard the song `` The Letter '' by The Medallions .
</item 11>

<item 12>
The Joker (Steve Miller Band song)
The Joker ( Steve Miller Band song ) - wikipedia The Joker ( Steve Miller Band song ) Jump to : navigation , search `` The Joker ( song ) '' redirects here .
For other songs with the same title , see Joker ( disambiguation ) . `` The Joker '' Cover of the 1973 single Single by Steve Miller Band from the album The
Joker B - side `` ' see track listings ' '' Released October 1973 Format 7 '' Single , 12 '' single , Cassette single ( Original Releases ) , CD single and
Digital download ( Post Releases ) . Genre Rock , blues rock , southern rock Length 4 : 26 ( Album version ) ; 3 : 35 ( 7 '' version / Radio edit ) and 6 : 20 (
Extended version ) Label Capitol Records ; EMI - Odeon ; London Records , Parlophone Records , EMI Bovema , Odeon Records .
</item 12>

<item 13>
The Joker (Steve Miller Band song)
Formats and track listings ( edit ) 7 '' single ( 1973 ) `` The Joker '' -- 3 : 36 `` Something to Believe In '' -- 4 : 40 7 '' single ( 1983 - live version )
`` The Joker '' ( live ) -- 2 : 55 `` Take the Money and Run '' ( live ) -- 3 : 49 7 '' single ( 1990 ) `` The Joker '' ( single version ) -- 3 : 34 `` Do n't
Let Nobody Turn You Around '' -- 2 : 27 12 '' maxi ( 1990 ) `` The Joker '' ( LP version ) -- 4 : 22 `` Do n't Let Nobody Turn You Around '' -- 2 : 27 `` Shu Ba
Da Du Ma Ma Ma '' -- 5 : 39 CD maxi ( 1990 ) `` The Joker '' ( single version ) -- 3 : 34 `` Do n't Let Nobody Turn You Around '' -- 2 : 27 `` Shu Ba Da Du Ma
Ma Ma Ma '' -- 3 : 33 `` Living in the U.S.A. ''
</item 13>

<item 14>
The Joker (Steve Miller Band song)
( live ) ( 1983 ) String Module Error : Match not found1983 `` Take the Money and Run '' ( live ) / `` The Joker '' ( live ) ( 1983 ) String Module Error :
Match not found1983 `` Shangri - La '' ( 1984 ) Shangri - La1984 `` The Joker '' ( 1990 , reissue ) Cover of the 1990 reissue Steve Miller Band singles
chronology `` Ya Ya '' ( 1988 ) Ya Ya1988 `` The Joker '' ( 1990 ) The Joker1990 `` Wide River '' ( 1993 ) Wide River1993 `` The Joker '' is a song by the Steve
Miller Band from their 1973 album The Joker . It is one of two Steve Miller Band songs that feature the nonce word `` pompatus '' . The song topped the US
Billboard Hot 100 in early 1974 .
</item 14>

<item 15>
The Joker (Steve Miller Band song)
Compilations Anthology Living in the U.S.A. Greatest Hits 1974 -- 78 The Very Best of the Steve Miller Band Young Hearts Singles `` The Joker '' `` Take the
Money and Run '' `` Rock'n Me '' `` Fly Like an Eagle '' `` Jet Airliner '' `` Jungle Love '' `` Swingtown '' `` Abracadabra '' `` I Want to Make the World Turn
Around '' Songs `` Mercury Blues '' `` You Send Me '' `` Gangster of Love '' Related articles Discography Book : Steve Miller Band Fatboy Slim Fatboy Slim
discography Norman Cook discography Studio albums Better Living Through Chemistry You 've Come a Long Way ,
</item 15>

<item 16>
The Joker (Steve Miller Band song)
1974 ( one week ) Succeeded by `` Show and Tell '' by Al Wilson Preceded by `` Itsy Bitsy Teeny Weeny Yellow Polka Dot Bikini '' by Bombalurina Irish IRMA
number - one single September 6 , 1990 ( two weeks ) Succeeded by `` I Useta Lover '' by The Saw Doctors Preceded by `` Itsy Bitsy Teeny Weeny Yellow Polka Dot
Bikini '' by Bombalurina UK Singles Chart number - one single September 9 , 1990 ( two weeks ) Succeeded by `` Show Me Heaven '' by Maria McKee Preceded by ``
Verdammt , ich lieb ' dich '' by Matthias Reim Dutch Top 40 number - one single November 3 , 1990 ( two weeks ) Succeeded by `` Show Me Heaven '' by Maria McKee
Preceded by `` Verdammt , ich lieb ' dich '' by Matthias Reim Dutch Nationale Top 100 number - one single November 10 ,
</item 16>

<item 17>
The Joker (Steve Miller Band song)
lang covered it on her album Drag ( 1997 ) on which all the songs have the theme of smoking or cigarettes . The song was released as a single . Black Train Jack
covered it on their album You 're not alone ( 1994 ) . Fettes Brot did a German rendition of the song in 2001 , retitled as `` The Großer '' ( English
translation `` The big guy '' ) . Fatboy Slim reworked the song on his 2004 album Palookaville , featuring Bootsy Collins on lead vocals . This cover version
reached No. 32 on the UK Singles Chart in 2005 . Mike Myers did a cover to the song , playing a sitar , in The Love Guru . Post-grunge band Puddle of Mudd
covered it on their covers album Re : ( disc ) overed . Album tracks ( edit ) In 1998 , Todd Snider covered the song on his Viva Satellite album . Spearhead
recorded a cover for the compilation CD Hempilation 2 ( 1998 ) .
</item 17>

<item 18>
The Joker (Steve Miller Band song)
Steve Miller recorded an unreleased demo of this song 's music with the lyrics of his other song , Take the Money and Run . The 2012 song Diese Tage with German
and English lyrics by KRIS feat Dante Thomas uses the chorus of `` The Joker '' . Country rapper Colt Ford sampled this song for his song `` Gangsta of Love ''
. `` Wow Wow '' by Neil Cicierega from the album `` Mouth Moods '' mixes `` The Joker '' with Will Smith 's `` Wild Wild West '' , `` All Star '' by Smash Mouth
and `` Cowboy '' by Kid Rock . In popular culture ( edit ) In 1996 , `` The Joker '' inspired a comedy film , The Pompatus of Love . References and footnotes (
edit ) ^ Jump up to : `` Steve Miller Band > Charts & Awards > Billboard Singles '' . allmusic . Retrieved October 5 , 2009 . ^ Jump up to : `` Chart Stats -
The Steve Miller Band - The Joker '' . Retrieved October 5 , 2009 . Jump up ^ `` irishcharts.ie search results '' .
</item 18>

<item 19>
The Joker (Steve Miller Band song)
Lyrics of this song at MetroLyrics Steve Miller Band Steve Miller Kenny Lee Lewis Gordy Knudtson Joseph Wooten Jacob Peterson Norton Buffalo Tim Davis Boz
Scaggs Lonnie Turner James Cooke Lance Haas Jim Peterman Glyn Johns Ben Sidran Nicky Hopkins Bobby Winkelman Charlie McCoy Jack King Ross Valory Gerald Johnson
Dick Thompson Jim Keltner Roger Allen Clark Gary Mallaber Nick DeCaro John King David Denny Greg Douglass Byron Allred John Massaro Billy Peterson Ricky
Peterson Bob Malach Leo Sidran Jay Bird Koder Joey Heinemann Sonny Charles Studio albums Children of the Future Sailor Brave New World Your Saving Grace Number
5 Rock Love Recall the Beginning ... A Journey from Eden The Joker Fly Like an Eagle Book of Dreams Circle of Love Abracadabra Italian X Rays Living in the 20th
Century Born 2 B Blue ( Steve Miller solo album ) Wide River Bingo ! Let Your Hair Down Live albums Live at the Fillmore Auditorium Steve Miller Band Live !
Compilations Anthology Living in the U.S.A.
</item 19>

<item 20>
The Joker (Steve Miller Band song)
-- 3 : 59 Personnel ( edit ) Steve Miller -- guitar , lead vocals Gerald Johnson -- bass , backing vocals Dick Thompson -- organ John King -- drums
Certifications ( edit ) Country Certification Date Sales certified Sweden Gold February 6 , 1991 25,000 United Kingdom Silver October 1 , 1990 200,000 United
States Gold January 11 , 1974 1,000,000 Charts ( edit ) Weekly charts ( edit ) Chart ( 1973 / 1974 ) Peak position US Billboard Hot 100 Canadian RPM Top Singles
Dutch Daverende 30 18 Dutch Top 40 18 Australia Kent Music Report 8 Chart ( 1990 / 1991 ) Peak position Austrian Singles Chart 5 Dutch Nationale Top 100 Dutch
Top 40 French SNEP Singles Chart 33 Irish Singles Chart New Zealand RIANZ Singles Chart Norwegian Singles Chart Swedish Singles Chart Swiss Singles Chart 5 UK
Singles Chart Year - end charts ( edit ) Chart ( 1991 ) Position New Zealand ( Recorded Music NZ ) 20 Preceded by `` Time in a Bottle '' by Jim Croce Billboard
Hot 100 number one single January 12 ,
</item 20>
=== END ITEM id=7129c828d20570a7 ===

=== ITEM id=8f52ec75238b2960 ===
Gold sentences and facts:
Sentence 0:  Jan Kodeš and Margaret Court won the singles titles.
  Fact 0.0: Jan Kodeš won the singles titles.
  Fact 0.1: Margaret Court won the singles titles.
Sentence 1:  She is currently a Christian minister in Perth, Western Australia.
  Fact 1.0: A woman referred to in this sentence is currently a Christian minister.
  Fact 1.1: The Christian minister referred to in this sentence is based in Perth, Western Australia.

Retrieved items:
<item 1>
2004 Canada Masters – Doubles
The 2004 Canada Masters – Doubles was the men's singles event of the one hundred and fifteenth edition of the Canada Masters; a WTA Tier I tournament and the
most prestigious men's tennis tournament held in Canada.

 Mahesh Bhupathi and Max Mirnyi were the defending champions.

 They were both present but did not compete together.

 Mirnyi partnered with Jonas Björkman, but Bhupathi and partner Leander Paes defeated them 6–4, 6–2, in the final.
</item 1>

<item 2>
1970 French Open
The 1970 French Open was a tennis tournament that was held at the Stade Roland Garros in Paris in France from 25 May through 7 June 1970.

 It was the 69th edition of the French Open, the 40th to be open to foreign competitors, and the second Grand Slam of the year.

 Jan Kodeš and Margaret Court won the singles titles.
</item 2>

<item 3>
Carlos Fernandes (tennis)
At Roland Garros 1962, Fernandes lost to Lundquist in round two.

 At Wimbledon he lost in round one to Neale Fraser's brother John.

 At 1963 French Open he lost in round one to Christian Duxin.

 In round one of Wimbledon he led a young Arthur Ashe by two sets to 0, but lost in five sets.

 At Wimbledon 1964 he lost in round two to Gene Scott.

 An ankle injury in 1964 took its' toll and Fernandes played less after that.

 As Open tennis arrived, Fernandes was reaching the end of his career.

 He lost in round one of 1968 French Open to Bernard Montrenaud.

 At Wimbledon he lost in round one to Mike Sangster.
</item 3>

<item 4>
Michael Venus (tennis)
Michael Venus (born 16 October 1987) is a New Zealand professional tennis player.

 He reached a career high singles ranking of 274 in July 2011, but is much better known as a leading doubles player with a huge serve.

 His highest ranking in this discipline is 12, gained in July 2017.

 He won the final of the 2017 French Open partnering with American Ryan Harrison, and followed that with a runner-up finish in the 2017 US Open mixed doubles
with Chan Hao-ching of Chinese Taipei as his partner.
</item 4>

<item 5>
1983 Wimbledon Championships – Men's Doubles
The Men's Doubles tournament at the 1983 Wimbledon Championships was held from August 30 to September 11, 1983, on the outdoor grass courts at the All England
Lawn Tennis and Croquet Club in the Wimbledon district of London, England.

 Peter McNamara and Paul McNamee were the defending champions.

 Peter McNamara did not compete this year while McNamee partnered with Brian Gottfried, losing in the quarterfinals to Anders Jarryd and Hans Simonsson.

 Peter Fleming and John McEnroe won the title, defeating Tim Gullikson and Tom Gullikson in the final.
</item 5>

<item 6>
1981 Pepsi Grand Slam
The 1981 Pepsi Grand Slam was a men's tennis tournament played on outdoor clay courts in Boca Raton, Florida, USA The event was part of the 1981 Volvo Grand
Prix circuit.

 It was the sixth edition of the tournament and was held from February 14 through February 15, 1981.

 Four–time winner and defending champion Björn Borg withdrew a day before the tournament began after coming down with the flu.

 He was replaced by Vitas Gerulaitis.

 John McEnroe won the singles title and $150,000 first prize money.
</item 6>

<item 7>
1977 Italian Open (tennis)
The 1977 Italian Open was a combined men's and women's tennis tournament that was played by men on outdoor clay courts at the Foro Italico in Rome, Italy.

 The men's tournament was part of the Colgate-Palmolive Grand Prix circuit while the women's tournament was part of the Colgate Series.

 The tournament was held from 16 May through 22 May 1977.

 The singles titles were won by eight-seeded Vitas Gerulaitis and fifth-seeded Janet Newberry who earned $21,000 and $6,000 first-prize money respectively.

 Gerulaitis competed despite being contracted to play for the Indiana Loves World Team Tennis (WTT) franchise and was fined $19,000 for failing to play Björn
Borg in the weekend of the final.
</item 7>

<item 8>
1982 French Open – Men's Doubles
The Men's Doubles tournament at the 1982 French Open was held from 24 May until 6 June 1982 on the outdoor clay courts at the Stade Roland Garros in Paris,
France.

 Sherwood Stewart and Ferdi Taygan won the title, defeating Hans Gildemeister and Belus Prajoux in the final.
</item 8>

<item 9>
2001 Milan Indoor – Singles
Marc Rosset was the defending champion at the Milan Indoor tennis tournament but lost in the second round to Greg Rusedski.
</item 9>

<item 10>
Marc Rosset
Marc Rosset (born 7 November 1970) is a former professional tennis player from Switzerland who is best remembered for winning the men's singles gold medal at
the 1992 Olympic Games.

 He also won one Grand Slam doubles title at the French Open in 1992 partnering compatriot Jakob Hlasek.
</item 10>

<item 11>
1972 French Open – Men's Singles
Jan Kodes was the two-time defending champion, but lost in the quarterfinals to Patrick Proisy.
</item 11>

<item 12>
Jorge Lozano
In Davis Cup play, represented Mexico for 15 years, 1981–1995, won 12 doubles matches, and lost 12 as well.

 He lost 11 singles matches, and won 8, making his overall win / loss record at the Davis Cup 20–23.

 Lozano won his first title at Forest Hills in 1988, with his partner Todd Witsken, and won his last at Athens in 1993.

 He resides in Guadalajara, Mexico where he directs a tennis academy for kids and also coaches the men and women tennis team at the University Tec de Monterrey.

 He is currently the captain of the Mexican Davis Cup Team.
</item 12>

<item 13>
Jorge Lozano
Jorge Lozano (born 17 May 1963 in San Luis Potosí) is a retired professional tennis player from Mexico.

 He reached his highest doubles ranking of World No. 4 in August 1988.

 His highest singles ranking was World No. 51, achieved the following month.

 During his career, he won two mixed doubles titles at the French Open: in 1990 with Arantxa Sánchez, and in 1988 with Lori McNeil.

 He reached the round of 16 in singles at the 1988 US Open and also the semifinal in doubles that same year.

 Qualified twice for the Doubles Masters at the Royal Albert Hall in London and reached the semifinals in 1988.

 In his career, he won nine doubles titles, but no singles titles.

 He turned professional in 1986, and in his career, he won $U.S.739,424 in prize money.

 He was the first player to be beaten by Pete Sampras in the main draw of a Grand Slam tournament, at the French Open in 1989.
</item 13>

<item 14>
Pam Teeguarden
Pam Teeguarden (born April 17, 1951) is a former American professional tennis player in the 1970s and 1980s, ranked in the top 20 from 1970–1975, according to
"John Dolan's Women's Tennis Ultimate Guide", prior to computer rankings.

 She won two Grand Slam Doubles Titles and was a quarter finalist in singles at the U.S. Open and The French Open.

 Her father Jerry, a well known coach, helped Margaret Court win the coveted Grand Slam (all four Grand Slam titles in one year) in 1970 and Virginia Wade to
her 1977 Wimbledon triumph.

 Teeguarden was voted the "Most Watchable Player" based on play and appearance by a group of Madison Avenue advertising executives or "Mad Men" while playing at
the US Open.

 Teeguarden played in 19 consecutive US Opens, holding the record until Chris Evert played in 20.

 She wore the first all black outfit in the history of tennis in 1975 at The Bridgestone Doubles Championships in Tokyo, starting a trend that is still popular
today.
</item 14>

<item 15>
1996 Nottingham Open – Singles
Javier Frana was the defending champion but lost in the first round to Marc-Kevin Goellner.
</item 15>

<item 16>
1978 World Championship Tennis Finals
The 1978 World Championship Tennis Finals was a men's tennis tournament played on indoor carpet courts.

 It was the 8th edition of the WCT Finals and was part of the 1978 Colgate-Palmolive Grand Prix, as the World Championship Tennis and the Grand Prix circuits
were now combined.

 It was played at the Moody Coliseum in Dallas, Texas in the United States and was held from May 9 through May 14, 1978.

 Third-seeded Vitas Gerulaitis won the title and $100,000 first-prize money.
</item 16>

<item 17>
Martin Legner
Martin Legner (born December 17, 1961 in Tyrol) is a professional Austrian wheelchair tennis player who has been ranked number one for wheelchair doubles.

 Legner has won the Australian Open doubles title four times with Robin Ammerlaan since 2000, and has won eight doubles titles.

 Six of them are Australian Open Titles, the other two being French Open titles.

 He has won one French Open and one Australian Open singles title.

 He has represented his country at every Summer Paralympics since 1992, and has competed in both singles and doubles at all of those Games.

 His favorite surfaces are clay and hard court.

 As of April 7, 2007 his highest singles rank was number three.

 Also of that date, he was ranked number six for singles and doubles.

 His wheelchair is manufactured by Kronbickler.

 Legner is a fan of Bob Marley, and listens to his music aside from tennis.
</item 17>

<item 18>
Carlos Fernandes (tennis)
Carlos Fernandes (1936-) is a retired Brazilian tennis player.

 He had a good all-round game with excellent passing shots and moved fast around the court.

 Fernandes had a reputation for being a charismatic ladies man.

 He later became a coach.

 He made his Grand Slam debut at Wimbledon 1957, losing in the opening round to Jorgen Ulrich.

 At Roland Garros in 1958, Fernandes lost in round one to Pierre Darmon.

 At Wimbledon he lost in round one to Butch Buchholz.

 At 1959 French Open, Fernandes lost in round three to Jacques Brichant.At Wimbledon he lost in round two to Neale Fraser.

 At French Open 1960, Fernandes lost in round three to Bobby Wilson and at Wimbledon lost in round two to Wolfgang Stuck.

 At 1961 French Open, Fernandes achieved his best Grand Slam singles result by beating Pierre Darmon and Bob Hewitt before losing to Jan-Erik Lundquist in the
quarter finals.

 He lost in round two of Wimbledon to Wilson.

 At Roland Garros 1962, Fernandes lost to Lundquist in round two.
</item 18>

<item 19>
Kim Warwick
Kim Warwick (born 8 April 1952) is an Australian former professional male tennis player who competed on the ATP Tour from 1970–1987 reaching the final of the
singles Australian Open in 1980.

 He defeated over 35 players ranked in the top 10 including Guillermo Vilas, Raul Ramerez, Vitas Gerulaitis, Jan Kodeš, Bob Lutz and Arthur Ashe.

 Warwick's career-high singles ranking was World No. 15, achieved in 1981.

 He won three singles titles and 26 doubles, including Australian Open 1978 (with Wojtek Fibak) and Australian Open 1980 and 1981, Roland Garros 1986 and also a
runner-up in Australian Open 1985, all of them partnering fellow countryman Mark Edmondson.

 Partnering with Evonne Goolagong, he won the French Open 1972, defeating Françoise Dürr and Jean-Claude Barclay in the final 6–2, 6–4.

 Evonne and Kim were finalists in 1972 at Wimbledon against Rosie Casals and Ilie Năstase who won 6–4, 6–4.
</item 19>

<item 20>
Margaret Court
Margaret Court {'1': ", '2': ", '3': ", '4': "} (née Smith; born 16 July 1942), also known as Margaret Smith Court, is a retired Australian tennis player and
former world No. 1.

 She is currently a Christian minister in Perth, Western Australia.

 In tennis, she amassed more major titles than any other player in history.
</item 20>
=== END ITEM id=8f52ec75238b2960 ===

=== ITEM id=551c943edf9d3079 ===
Gold sentences and facts:
Sentence 0: Heavenly Creatures is a 1994 New Zealand psychological drama directed by Peter Jackson, from a screenplay he co-wrote with his partner, Fran Walsh, about the notorious 1954 Parker–Hulme murder case in Christchurch, New Zealand.
  Fact 0.0: Heavenly Creatures is a 1994 New Zealand psychological drama.
  Fact 0.1: Heavenly Creatures was directed by Peter Jackson.
  Fact 0.2: Peter Jackson co-wrote the screenplay with his partner, Fran Walsh.
  Fact 0.3: Heavenly Creatures is about the notorious 1954 Parker-Hulme murder case.
  Fact 0.4: The Parker-Hulme murder case took place in Christchurch, New Zealand.
Sentence 1:  The main premise deals with the relationship between two teenage girls, Pauline Parker and Juliet Hulme, who murder Parker's mother.
  Fact 1.0: The main premise of Heavenly Creatures deals with the relationship between two teenage girls, Pauline Parker and Juliet Hulme.
  Fact 1.1: Pauline Parker and Juliet Hulme murder Pauline Parker's mother.
Sentence 2: Anne Perry (born 28 October 1938 as Juliet Marion Hulme) is an English author of historical detective fiction, best known for her Thomas Pitt and William Monk series.
  Fact 2.0: Anne Perry was born on 28 October 1938 as Juliet Marion Hulme.
  Fact 2.1: Anne Perry is an English author of historical detective fiction.
  Fact 2.2: Anne Perry is best known for her Thomas Pitt and William Monk series.

Retrieved items:
<item 1>
Helen Atkinson-Wood
Helen Atkinson-Wood (born 14 March 1955) is an English actress and comedian born in Cheadle Hulme, Cheshire.
</item 1>

<item 2>
Hysterical Blindness (film)
Hysterical Blindness is a TV movie made for HBO, directed by Mira Nair and starring Gena Rowlands, Uma Thurman, Juliette Lewis and Ben Gazzara.

 The movie premiered on HBO on August 21, 2002 to good reviews.

 In 2003, Uma Thurman won a Golden Globe Award for her portrayal of Debby Miller.

 Ben Gazzara and Gena Rowlands also won Best Supporting Actor/Actress awards for their performances as Virginia Miller and Nick Piccolo at the 2003 Emmy Awards.
</item 2>

<item 3>
Keri Hulme
Keri Hulme (born 9 March 1947) is a New Zealand writer.

 Her only novel, "The Bone People", won the Booker Prize in 1985.
</item 3>

<item 4>
Kate Winslet filmography
Kate Winslet is a British actress and singer who has appeared in numerous films and television series.

 Her film debut was as Juliet Hulme in the 1994 film "Heavenly Creatures".

 She went on to appear in the later 1990s films "Sense and Sensibility" as Marianne Dashwood (1995), which earned her a nomination for the Academy Award for
Best Supporting Actress, "Jude" as Sue Bridehead (1996), "Hamlet" as Ophelia (1996) and "Titanic" as Rose DeWitt Bukater (1997).

 For her role in "Titanic", it earned her Best Actress nominations for an Academy Award, Golden Globe and Screen Actors Guild Award.
</item 4>

<item 5>
Hulder
A hulder is a seductive forest creature found in Scandinavian folklore.

 (Her name derives from a root meaning "covered" or "secret".)

 In Norwegian folklore, she is known as huldra ("the [archetypal] hulder", though folklore presupposes that there is an entire Hulder race and not just a single
individual).

 She is known as the skogsrå "forest spirit" or Tallemaja "pine tree Mary" in Swedish folklore, and ulda in Sámi folklore.

 Her name suggests that she is originally the same being as the völva divine figure Huld and the German Holda.
</item 5>

<item 6>
Summer Holiday (1963 film)
Summer Holiday is a British CinemaScope and Technicolor musical film featuring singer Cliff Richard.

 The film was directed by Peter Yates (his debut), produced by Kenneth Harper.

 The original screenplay was written by Peter Myers and Ronald Cass (who also wrote most of the song numbers and lyrics).

 The cast includes Lauri Peters, Melvyn Hayes, Teddy Green, Jeremy Bulloch, Una Stubbs, Pamela Hart, Jacqueline Daryl, Lionel Murton, Madge Ryan, David Kossoff,
Nicholas Phipps, Ron Moody and The Shadows.

 Herbert Ross choreographed the musical numbers.
</item 6>

<item 7>
Juliet Weber
Juliet Weber is a producer, director, writer, and an editor for the film industry.

 She co-produced films such as Fastpitch (2000) and Unchained Memories (2003).
</item 7>

<item 8>
Julia (1977 film)
Julia is a 1977 American drama film directed by Fred Zinnemann, from a screenplay by Alvin Sargent.

 It is based on a chapter from Lillian Hellman's book "Pentimento" about the author's relationship with a lifelong friend, "Julia," who fought against the Nazis
in the years prior to World War II.

 Hellman said the story was true, but critics have challenged its accuracy.

 The film in DeLuxe Color was produced by Richard Roth, with Julien Derode as executive producer and Tom Pevsner as associate producer.
</item 8>

<item 9>
Juno Temple
Juno Temple (born 21 July 1989) is an English actress.

 She has appeared in films such as " Black Mass", "The Other Boleyn Girl", "Wild Child", "Atonement", "Maleficent", "The Three Musketeers" and "The Dark Knight
Rises".

 She also had a starring role in the HBO period drama series "Vinyl".
</item 9>

<item 10>
The Bone People
The Bone People (styled by the writer and in some editions as the bone people) is a Booker Prize-winning 1984 novel by New Zealand writer Keri Hulme.
</item 10>

<item 11>
Parker–Hulme murder case
The Parker–Hulme murder case began in the city of Christchurch, New Zealand, on 22 June 1954, when Honora Rieper (also known as Honora Parker, her legal name)
was killed by her teenaged daughter, Pauline Parker, and Pauline's close friend Juliet Hulme (later known as Anne Perry).

 Parker was 16 at the time, while Hulme was 15.
</item 11>

<item 12>
Jane Henschel
Jane Henschel (born 2 March 1952) is an American operatic mezzo soprano.

 Henschel, who was born in Wisconsin, studied at the University of Southern California, and then pursued further studies in Germany, where she has made her
home.

 Her numerous opera appearances include Baba the Turk in Igor Stravinsky's "The Rake’s Progress" with Glyndebourne Festival Opera, the Saito Kinen Festival
Matsumoto, and the Salzburg festival; Brangäne in Richard Wagner’s "Die Walküre" with Paris Opéra and the Los Angeles Opera; the Principessa in Giacomo
Puccini’s "Suor Angelica" with conductor Riccardo Chailly and the Royal Concertgebouw Orchestra; Blanche de la Force in Francis Poulenc’s "Dialogues des
Carmélites" in Amsterdam; Kostelnicka Buryjovka in Leoš Janáček’s "Jenůfa" under Seiji Ozawa in Japan; and the Kabanicka in Janáček’s "Katya Kabanova" at the
Salzburg Festival among others.
</item 12>

<item 13>
Cate Blanchett
Catherine Elise Blanchett, {'1': ", '2': ", '3': ", '4': "} ( ; born 14 May 1969) is an Australian actress and theatre director.

 She has received international acclaim and many accolades, including two Academy Awards, three Golden Globe Awards, three BAFTA Awards, six AACTA Awards, and
three Screen Actors Guild Awards. Blanchett came to international attention for her role as Elizabeth I of England in Shekhar Kapur's 1998 film "Elizabeth", for
which she won the BAFTA Award for Best Actress, the Golden Globe Award, and earned her first Academy Award for Best Actress nomination.

 Her portrayal of Katharine Hepburn in Martin Scorsese's 2004 film "The Aviator" brought her critical acclaim and many accolades, including the Academy Award
for Best Actress in a Supporting Role, making her the only actor to win an Oscar for portraying another Oscar-winning actor.

 In 2013, she starred as Jasmine Francis in Woody Allen's "Blue Jasmine", for which she won numerous accolades including the Academy Award for Best Actress.
</item 13>

<item 14>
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
</item 14>

<item 15>
Chloe (film)
Chloe is a 2009 erotic thriller film directed by Atom Egoyan, a remake of the 2003 French film "Nathalie...".

 It stars Julianne Moore, Liam Neeson, and Amanda Seyfried in the title role.

 Its screenplay was written by Erin Cressida Wilson, based on the earlier French film, written by Anne Fontaine.
</item 15>

<item 16>
Holly Hunter
Holly Hunter (born March 20, 1958) is an American actress and producer.

 For her performance as Ada McGrath in the 1993 film "The Piano", she won the Academy Award for Best Actress, BAFTA Award for Best Actress in a Leading Role,
AACTA Award for Best Actress in a Leading Role, Golden Globe Award for Best Actress – Motion Picture Drama, and the Cannes Best Actress Award.

 She was also nominated for the Academy Award for Best Actress for "Broadcast News" (1987), and the Academy Award for Best Supporting Actress for "The Firm"
(1993) and "Thirteen" (2003).
</item 16>

<item 17>
Jules Wright
Jules Wright (25 February 1948 – 21 June 2015) was an Australian-born theatre director, a co-founder in 1984 of the Women’s Playhouse Trust (WPT), the first
resident woman director at the Royal Court Theatre, being only the second woman to direct on its main stage, and founder of the Wapping Project arts space.
</item 17>

<item 18>
Heavenly Creatures
Heavenly Creatures is a 1994 New Zealand psychological drama directed by Peter Jackson, from a screenplay he co-wrote with his partner, Fran Walsh, about the
notorious 1954 Parker–Hulme murder case in Christchurch, New Zealand.

 The film features Melanie Lynskey and Kate Winslet in their screen debuts with supporting roles by Sarah Peirse, Diana Kent, Clive Merrison, and Simon
O'Connor.

 The main premise deals with the relationship between two teenage girls, Pauline Parker and Juliet Hulme, who murder Parker's mother.

 The events of the film cover the period from their meeting in 1952 to the murder in 1954.
</item 18>

<item 19>
Dann Hume
Dann Hume (born Daniel Benjamin Cobbe, 1 September 1987, Whangaparaoa, New Zealand) is a singer-songwriter and record producer.

 Hume is the youngest of three brothers (with Peter Hume and Jon Hume) who make up the alternative rock band, Evermore since 1999.
</item 19>

<item 20>
Peter Elliott (actor)
Peter Elliott is a leading New Zealand actor.

 He has appeared in numerous television shows including "Shortland Street", "Gloss" and .

 He has also appeared in several movies including "Heavenly Creatures".

 Peter has a daughter Lucy Elliott who is an actress, playing character Dayna Jenkins on "Shortland Street" in 2013.
</item 20>
=== END ITEM id=551c943edf9d3079 ===

=== ITEM id=e742e756df1563cf ===
Gold sentences and facts:
Sentence 0: Rick Ray is an American filmmaker best known for his 2006 documentary film 10 Questions for the Dalai Lama which he wrote, filmed and directed.
  Fact 0.0: Rick Ray is an American filmmaker.
  Fact 0.1: Rick Ray is best known for his 2006 documentary film 10 Questions for the Dalai Lama.
  Fact 0.2: Rick Ray wrote, filmed and directed 10 Questions for the Dalai Lama.
Sentence 1: John Alan Lasseter (born January 12, 1957) is an American animator, film director, screenwriter, and film producer.
  Fact 1.0: John Alan Lasseter was born January 12, 1957.
  Fact 1.1: John Alan Lasseter is an American animator.
  Fact 1.2: John Alan Lasseter is an American film director.
  Fact 1.3: John Alan Lasseter is an American screenwriter.
  Fact 1.4: John Alan Lasseter is an American film producer.
Sentence 2:  He is also the Principal Creative Advisor for Walt Disney Imagineering.
  Fact 2.0: John Alan Lasseter is also the Principal Creative Advisor for Walt Disney Imagineering.

Retrieved items:
<item 1>
Cars 2
Cars 2 is a 2011 American computer-animated action comedy spy film produced by Pixar Animation Studios for Walt Disney Pictures.

 It is the sequel to 2006's "Cars", and features the voices of Owen Wilson, Larry the Cable Guy, Michael Caine, Emily Mortimer, John Turturro, and Eddie Izzard.

 In the film, race car Lightning McQueen and tow truck Mater head to Japan and Europe to compete in the World Grand Prix, but Mater becomes sidetracked with
international espionage.

 The film was directed by John Lasseter, written by Ben Queen, and produced by Denise Ream.
</item 1>

<item 2>
Ralph Bakshi
Ralph Bakshi (born October 29, 1938) is an American director of animated and live-action films.

 In the 1970s, he established an alternative to mainstream animation through independent and adult-oriented productions.

 Between 1972 and 2015, he directed ten theatrically released feature films, six of which he wrote.

 He has been involved in numerous television projects as director, writer, producer and animator.
</item 2>

<item 3>
Red's Dream
Red's Dream is a 1987 American computer-animated short film produced by Pixar and directed by John Lasseter.

 The short film, which runs four minutes, stars Red, a unicycle.

 Propped up in the corner of a bicycle store on a rainy night, Red dreams about a better place.

 "Red's Dream" was Pixar's second computer-animated short following "Luxo Jr." in 1986, also directed by Lasseter.
</item 3>

<item 4>
Off His Rockers
Off His Rockers is an animated short film produced by Walt Disney Feature Animation and released in 1992.

 It was released theatrically accompanying the film "Honey, I Blew Up the Kid".

 The film started as a side project of director Barry Cook, who, at the time, was working at Walt Disney Feature Animation Florida.

 Starting with a core of six people, the project ended up involving most of the Florida studio's staff of 73 (and some in California), all of whom "donated"
their time to the project beyond their official duties.
</item 4>

<item 5>
Walt Disney Studios Motion Pictures
Walt Disney Studios Motion Pictures (formerly Buena Vista Pictures Distribution and Buena Vista Film Distribution Company) is an American film distributor owned
by The Walt Disney Company.

 Established in 1953 as Buena Vista Film Distribution Company, the company handles theatrical distribution, marketing and promotion for films produced and
released by the Walt Disney Studios, including Walt Disney Pictures, Walt Disney Animation Studios, Pixar Animation Studios, DisneyToon Studios, Marvel Studios,
Lucasfilm, Disneynature, and Touchstone Pictures.

 The division took on its current name in late 2007, which before that had been Buena Vista Pictures Distribution since 1987.
</item 5>

<item 6>
John Lasseter
John Alan Lasseter (born January 12, 1957) is an American animator, film director, screenwriter, and film producer.

 He currently is the chief creative officer of Pixar Animation Studios, Walt Disney Animation Studios, and DisneyToon Studios.

 He is also the Principal Creative Advisor for Walt Disney Imagineering.
</item 6>

<item 7>
Toy Story 3
The film features an ensemble voice cast with Tom Hanks, Tim Allen, Joan Cusack, Don Rickles, Wallace Shawn, John Ratzenberger, Estelle Harris, Jodi Benson, and
John Morris reprising their roles from the previous films, along with Blake Clark as the voice of Slinky Dog (because Jim Varney died ten years before the
release of the film) and Ned Beatty, Michael Keaton, Whoopi Goldberg, Timothy Dalton, Kristen Schaal, Bonnie Hunt, and Jeff Garlin voicing the new characters
introduced in this film.
</item 7>

<item 8>
Toy Story 3
Toy Story 3 is a 2010 American 3D computer-animated comedy-drama film produced by Pixar Animation Studios for Walt Disney Pictures.

 It is the third installment in Pixar's "Toy Story" series, and the sequel to 1999's "Toy Story 2".

 It was directed by Lee Unkrich, the editor of the first two films and the co-director of "Toy Story 2", written by Michael Arndt, while Unkrich wrote the story
along with John Lasseter and Andrew Stanton, respectively director and co-writer of the first two films.

 The plot focuses on the toys Woody, Buzz Lightyear, and their friends dealing with an uncertain future as their owner, Andy, prepares to leave for college.
</item 8>

<item 9>
D. Ross Lederman
David Ross Lederman (December 12, 1894 – August 24, 1972) was an American film director noted for his Western/action/adventure films of the 1930s and 1940s.
</item 9>

<item 10>
Mickey's Christmas Carol
Mickey's Christmas Carol is a 1983 American animated featurette produced by Walt Disney Productions and released by Buena Vista Distribution.

 It was directed and produced by Burny Mattinson.

 The cartoon is an adaptation of Charles Dickens' "A Christmas Carol", starring Scrooge McDuck as Ebenezer Scrooge.

 Many other Disney characters, primarily from the Mickey Mouse universe, "Robin Hood", and "The Adventures of Ichabod and Mr. Toad", were cast throughout the
film.
</item 10>

<item 11>
Lasseter Family Winery
Lasseter Family Winery is a winery located in Glen Ellen, Sonoma County, California.

 The winery was founded in 2000 by Pixar and Walt Disney Animation Studios CCO John Lasseter and his wife, Nancy Lasseter.

 The winery, once inhabited by the Grand Cru Winery, produces approximately 1,200 cases of French red wine blends annually, with the capacity to produce up to
6,000.

 The winery grows Bordeaux and Rhône varietals on 27 acres.

 One of the Lasseters' winemaking mentors was Jess Jackson, of Kendall-Jackson.
</item 11>

<item 12>
Rick Carter
Rick Carter (born 1950) is an American production designer and art director.

 He is known for his work in the film "Forrest Gump", which earned him an Oscar nomination, as well as numerous nominations of other awards for his work in
"Amistad" and "A.I. Artificial Intelligence".

 Other films include "Cast Away", "War of the Worlds", "What Lies Beneath", "Jurassic Park", "Avatar", and "Back to the Future Part II" and "Part III".

 Many of the films that he has worked on are directed by Steven Spielberg or Robert Zemeckis.

 For his part in the Art Direction of "Avatar", he was awarded the Academy Award for Best Production Design alongside Robert Stromberg and Kim Sinclair.

 In 2013, Carter won his second Academy Award, for production design on Steven Spielberg's biopic, "Lincoln".
</item 12>

<item 13>
Toy Story
Toy Story is a 1995 American computer-animated buddy comedy adventure film produced by Pixar Animation Studios for Walt Disney Pictures.

 The directorial debut of John Lasseter, "Toy Story" was the first feature-length computer-animated film and the first feature film produced by Pixar.

 Taking place in a world where anthropomorphic toys pretend to be lifeless whenever humans are present, the film's plot focuses on the relationship between
Woody, an old-fashioned pullstring cowboy doll (voiced by Tom Hanks), and Buzz Lightyear, an astronaut action figure (voiced by Tim Allen), as they evolve from
rivals competing for the affections of Andy, their owner, to friends who work together to be reunited with Andy as his family prepares to move to a new home.

 The screenplay was written by Joss Whedon, Andrew Stanton, Joel Cohen and Alec Sokolow, based on a story by Lasseter, Pete Docter, Stanton and Joe Ranft.

 The film features music by Randy Newman, and was executive-produced by Steve Jobs and Edwin Catmull.
</item 13>

<item 14>
Bambi
Bambi is a 1942 American animated film directed by David Hand (supervising a team of sequence directors), produced by Walt Disney and based on the book "Bambi,
a Life in the Woods" by Austrian author Felix Salten.

 The film was released by RKO Radio Pictures on August 13, 1942, and is the fifth Disney animated feature film.
</item 14>

<item 15>
Luxo Jr.
Luxo Jr. is a 1986 American computer-animated short film produced by Pixar and directed by John Lasseter.

 The two-minute short film revolves around one larger and one smaller desk lamp.

 The larger lamp, named Luxo Sr., looks on while the smaller, "younger" Luxo Jr.

 plays exuberantly with a ball that it accidentally deflates.

 "Luxo Jr." was Pixar's first animation after Ed Catmull and John Lasseter left Industrial Light and Magic's computer division.

 It is the source of the hopping desk lamp included in Pixar's corporate logo.
</item 15>

<item 16>
Walt Disney Pictures
Walt Disney Pictures, Inc. is an American film production company and a subsidiary of Walt Disney Studios, owned by The Walt Disney Company.

 The division is based at the Walt Disney Studios in Burbank, California, and is the main producer of live-action feature films within the Walt Disney Studios
unit.

 It took on its current name in 1983.

 Today, in conjunction with the other units of Walt Disney Studios, Walt Disney Pictures is classified as one of Hollywood's "Big Six" film studios.

 Films produced by Walt Disney Animation Studios and Pixar Animation Studios are also released under this brand.
</item 16>

<item 17>
Disney Renaissance
In the history of The Walt Disney Company, the Disney Renaissance refers to the era from 1989 to 1999 during which Walt Disney Feature Animation (renamed Walt
Disney Animation Studios in 2006) experienced a creative resurgence in producing successful animated films based on well-known stories, which restored public
and critical interest in The Walt Disney Company as a whole.

 During this era, the studio produced and released ten animated films: "The Little Mermaid" (1989), "The Rescuers Down Under" (1990), "Beauty and the Beast"
(1991), "Aladdin" (1992), "The Lion King" (1994), "Pocahontas" (1995), "The Hunchback of Notre Dame" (1996), "Hercules" (1997), "Mulan" (1998) and "Tarzan"
(1999).
</item 17>

<item 18>
Rick Ray
Rick Ray is an American filmmaker best known for his 2006 documentary film 10 Questions for the Dalai Lama which he wrote, filmed and directed.

 His documentary "Lynching Charlie Lynch", about the trials of former medical marijuana dispensary owner Charles C. Lynch, premiered at the 2011 San Luis Obispo
International Film Festival on March 9.
</item 18>

<item 19>
Jerry Beck
Peabody and Sherman", DreamWorks' "Madagascar", and "Bee Movie".

 Beck is also an entertainment industry consultant for TV and home entertainment productions and releases related to classic cartoons and operates the blog
"Cartoon Research."

 He appears frequently as a documentary subject and audio commentator on releases of A&E's "Cartoons Go to War" as well as DVD collections of "Looney Tunes",
"Popeye the Sailor", and "Woody Woodpecker" cartoons, on which he serves as consultant and curator.
</item 19>

<item 20>
Wreck-It Ralph
Wreck-It Ralph is a 2012 American 3D computer-animated fantasy-comedy film produced by Walt Disney Animation Studios and released by Walt Disney Pictures.

 It is the 52nd Disney animated feature film.

 The film was directed by Rich Moore, who has directed episodes of "The Simpsons" and "Futurama", and the screenplay was written by Phil Johnston and Jennifer
Lee from a story by Moore, Johnston, and Jim Reardon.

 John Lasseter served as the executive producer.

 The film features the voices of John C. Reilly, Sarah Silverman, Jack McBrayer, and Jane Lynch.

 The film tells the story of the eponymous arcade game villain who rebels against his role and dreams of becoming a hero.

 He travels between games in the arcade and ultimately must eliminate a dire threat that could affect the entire arcade and one that Ralph himself
unintentionally started.
</item 20>
=== END ITEM id=e742e756df1563cf ===

=== ITEM id=3b374d2f01c47202 ===
Gold sentences and facts:
Sentence 0: Liu Ailing (; born June 2, 1967) is a Chinese former footballer who played for the China national team at the 1991, 1995 and 1999 editions of the FIFA Women's World Cup.
  Fact 0.0: Liu Ailing was born on June 2, 1967.
  Fact 0.1: Liu Ailing is a Chinese former footballer.
  Fact 0.2: Liu Ailing played for the China national team at the 1991 FIFA Women's World Cup.
  Fact 0.3: Liu Ailing played for the China national team at the 1995 FIFA Women's World Cup.
  Fact 0.4: Liu Ailing played for the China national team at the 1999 FIFA Women's World Cup.
Sentence 1: The FIFA Women's World Cup is an international football competition contested by the senior women's national teams of the members of "Fédération Internationale de Football Association" (FIFA), the sport's global governing body.
  Fact 1.0: The FIFA Women's World Cup is an international football competition.
  Fact 1.1: The FIFA Women's World Cup is contested by the senior women's national teams of the members of FIFA.
  Fact 1.2: FIFA stands for Fédération Internationale de Football Association.
  Fact 1.3: FIFA is the sport's global governing body.

Retrieved items:
<item 1>
Sport Mundi Tournament
The Sport Mundi Tournament is a Spanish pre-season women's football invitational charitable tournament held every August in Irun since 2005.

 It is contested by four teams, usually including regional powerhouses Athletic Bilbao and Real Sociedad.

 Athletic is the most successful team in the competition with four titles, followed by Levante UD and Real Sociedad with two each.
</item 1>

<item 2>
Geri Donnelly
Geraldine "Geri" Donnelly (born 30 November 1965) is a Canadian former soccer player.

 A midfielder, she represented Canada at the 1995 and 1999 editions of the FIFA Women's World Cup and was named Canadian Player of the Year in 1996 and 1999.

 Donnelly was part of the Canadian squad who won the 1998 CONCACAF Women's Championship.

 She was selected as a member of the Canadian Soccer Hall of Fame in 2014.
</item 2>

<item 3>
Women's Nordic Football Championship
Women's Nordic Football Championship was an international football competition contested by the women's national football teams of the Nordic countries.

 The tournament was held annually between 1974 and 1982.

 Finland, Denmark and Sweden competed from the start, Norway joined the tournament in 1978.

 Iceland and Faroe Islands did not take part at the competition.
</item 3>

<item 4>
2016 COTIF Tournament
The 2016 L'Alcúdia International Football Tournament is a football competition which took place in July and August 2016.

 The 2016 edition was the first to feature only international youth teams.

 Previous editions have contained a mix of national selections and club selections.
</item 4>

<item 5>
1977 Italian Open (tennis)
The 1977 Italian Open was a combined men's and women's tennis tournament that was played by men on outdoor clay courts at the Foro Italico in Rome, Italy.

 The men's tournament was part of the Colgate-Palmolive Grand Prix circuit while the women's tournament was part of the Colgate Series.

 The tournament was held from 16 May through 22 May 1977.

 The singles titles were won by eight-seeded Vitas Gerulaitis and fifth-seeded Janet Newberry who earned $21,000 and $6,000 first-prize money respectively.

 Gerulaitis competed despite being contracted to play for the Indiana Loves World Team Tennis (WTT) franchise and was fined $19,000 for failing to play Björn
Borg in the weekend of the final.
</item 5>

<item 6>
Luan Zhili
Luan Zhili (born 6 January 1973) is a female discus thrower from PR China.

 She finished ninth at the 1997 World Championships and won the 1998 Asian Games, the latter in a personal best throw of 63.43 metres.

 The Chinese, and Asian, record is currently held by Xiao Yanling with 71.68 metres.
</item 6>

<item 7>
2009 Hansol Korea Open – Doubles
Chuang Chia-jung and Hsieh Su-wei were the defending champion, but Hsieh chose not to participate that year.

 Chuang partnered with Yan Zi, but they lost in the semifinals against Chan Yung-jan and Abigail Spears.

Chan Yung-jan and Abigail Spears won in the final 6–3, 6–4 against Carly Gullickson and Nicole Kriz.
</item 7>

<item 8>
Cassie Law
Cassandra (Cassie) Law is a former American women's rugby union player and was a member of the 1991 World Cup Championship team and the 1994 Women's World Cup
Team.

 She began her rugby career in 1985 while attending the University of Oregon.

 Post graduation in 1988, she moved to San Francisco, California to begin her federal career with the US Department of Veterans Affairs.

 Her rugby career continued in California playing for the Bay Area SheHawks (BASH) where she competed from 1988 - 1995 winning 3 National Titles.

 During these years, she represented the Pacific Coast Grizzlies territorial team and was selected to join the USA Eagles Women's National Rugby Team competing
from 1990 - 1994.

 Her competitive rugby career as a United States Eagle began at the 1990 World Cup Festival in New Zealand and continued through the 1991 Inaugural Women's
Rugby World Cup Championship in Cardiff, Wales where the United States defeated England in the Final to take gold and the 1994 Women's Rugby World Cup in
Edinburgh, Scotland where the Eagles fell to England taking second place.
</item 8>

<item 9>
2001 Goodwill Games
The 2001 Goodwill Games was the fifth and final edition of the international multi-sport event.

 The competition was held in Brisbane, Queensland, Australia from 29 August to 9 September 2001.

 A total around 1300 athletes took part in 14 sporting competitions.
</item 9>

<item 10>
Gambia women's national football team
The Gambia women's national football team represents the Gambia in international football competition.

 The team, however, has not competed in a match recognised by FIFA, the sport's international governing body, despite that organised women's football has been
played in the country since 1998.

 The Gambia has two youth teams, an under-17 side that has competed in FIFA U-17 Women's World Cup qualifiers, and an under-19 side that withdrew from regional
qualifiers for an under-19 World Cup.

 The development of a national team faces challenges similar to those across Africa, although the national football association has four staff members focusing
on women's football.
</item 10>

<item 11>
EAFF E-1 Football Championship (women)
EAFF E-1 Football Championship is an international football competition in East Asia for national teams of the East Asian Football Federation (EAFF).

 The competition between women's national teams is held alongside men's competition.
</item 11>

<item 12>
FIFA Women's World Cup
The FIFA Women's World Cup is an international football competition contested by the senior women's national teams of the members of "Fédération Internationale
de Football Association" (FIFA), the sport's global governing body.

 The competition has been held every four years since 1991, when the inaugural tournament, then called the Women's World Championship, was held in China.
</item 12>

<item 13>
Liu Ailing
Liu Ailing (; born June 2, 1967) is a Chinese former footballer who played for the China national team at the 1991, 1995 and 1999 editions of the FIFA Women's
World Cup.

 She won a silver medal at the 1996 Atlanta Olympics and participated at the 2000 Sydney Olympics.

 A playmaking midfielder, she played professional club football in Japan and the United States.
</item 13>

<item 14>
Australia women's national soccer team
The Australian women's national soccer team represents Australia in international women's soccer at the senior level.

 The team is overseen by the governing body for soccer in Australia, Football Federation Australia (FFA), which is currently a member of the Asian Football
Confederation (AFC) and the regional ASEAN Football Federation (AFF) since leaving the Oceania Football Confederation (OFC) in 2006.

 The team's official nickname is the Matildas (from the Australian folk song "Waltzing Matilda"), having been known as the Female Socceroos before 1995.

 The current team manager is Alen Stajcic.
</item 14>

<item 15>
Togo women's national football team
The Togo women's national football team (French: "Équipe du Togo féminine de football" ) represents the Togolese Republic in women's international football
competition since 2006.

 Togo is managed by the Fédération Togolaise de Football (FTF), the governing body of football in Togo.

 The team only played five FIFA-recognised matches, all in 2006.

 Their current manager is Paul Zoungbede.

 Togo's home stadium is the Stade de Kégué, located in Lomé.
</item 15>

<item 16>
EAFF E-1 Football Championship
EAFF E-1 Football Championship, known as the East Asian Football Championship from 2003 to 2010, and the EAFF East Asian Cup for the 2013 and 2015 editions, is
a men's international football competition in East Asia for member nations of the East Asian Football Federation (EAFF).

 Before the EAFF was founded in 2002, the Dynasty Cup was held between the East Asian top four teams, and was regarded as the unofficial East Asian
Championship.

 There is a separate competition for both men (first held in 2003) and women (first held in 2005).

 There was also a combined points competition in 2005, where the results of the men's and women's teams are added together (not including qualifiers).
</item 16>

<item 17>
2000 AXA Cup
The 2000 AXA Cup was a men's tennis tournament played on indoor hard courts in London and was part of the International Series Gold of the 2000 ATP Tour.

 It was the 23rd edition of the tournament and ran from February 21 through February 27, 2000.

 Marc Rosset won the singles title.
</item 17>

<item 18>
Clare Taylor
Clare Elizabeth Taylor MBE (born 22 May 1965) is an English sportswoman, the first woman to have played on a World Cup team in both cricket and football.

 She represented England at both cricket, as a member of the winning World Cup cricket team in 1993, and football (World Cup 1995).

 She was awarded the MBE in the Queen's Birthday Honours in 2000 for her services to women’s sport.

 Taylor attended Moor End High School and still has her name on the athletics records board.
</item 18>

<item 19>
1999 Italian Open – Women's Doubles
The 1999 Italian Open – Doubles was the doubles event of the fifty-fifth edition of the tennis tournament played at Rome, Italy, the most prestigious tennis
tournament in Southern Europe.

 It was the fifth WTA Tier I tournament of the year, and part of the European claycourt season.

 Virginia Ruano Pascual and Paola Suárez were the defending champions, but lost to Martina Hingis and Anna Kournikova in the quarterfinals.
</item 19>

<item 20>
Women's football at the 2015 Pacific Games
The 2015 Pacific Games women's football tournament was the 4th edition of the Pacific Games women's football tournament.

 The women's football tournament was held in Port Moresby, Papua New Guinea between 6–16 July 2015 as part of the 2015 Pacific Games.

 The tournament was open to full women's national teams (unlike the men's tournament, which was age-restricted).
</item 20>
=== END ITEM id=3b374d2f01c47202 ===
