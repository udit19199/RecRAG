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

=== ITEM id=524691f071760475 ===
Gold sentences and facts:
Sentence 0: `` Too Much Time on My Hands '' is the second single released from Styx 's 1981 triple - platinum album Paradise Theatre . It was written and sung by Tommy Shaw , who also plays the lead guitar solo during the break in the song .
  Fact 0.0: 'Too Much Time on My Hands' is the second single released from Styx's 1981 triple-platinum album Paradise Theatre.
  Fact 0.1: 'Too Much Time on My Hands' was written by Tommy Shaw.
  Fact 0.2: 'Too Much Time on My Hands' was sung by Tommy Shaw.
  Fact 0.3: Tommy Shaw plays the lead guitar solo during the break in 'Too Much Time on My Hands'.

Retrieved items:
<item 1>
Too Much Time on My Hands
References ( edit ) Jump up ^ `` Styx '' . Jump up ^ `` Jimmy Fallon & Paul Rudd recreate Styx Too Much Time On My Hands video - EW.com '' . Entertainment
Weekly 's EW.com . Jump up ^ `` Jimmy Fallon and Paul Rudd re-create Styx 's ' Too Much Time On My Hands ' video '' . UPI. 30 April 2016 . Jump up ^ Jimmy
Fallon & Paul Rudd Recreate Styx Music Video . 29 April 2016 -- via YouTube . Jump up ^ `` Watch Jimmy Fallon 's and Paul Rudd 's Remake of Styx 's ' Too Much
Time on My Hands ' Video '' . Ultimate Classic Rock . 30 April 2016 . Jump up ^ Danielle Henderson ( 30 April 2016 ) . `` Jimmy Fallon and Paul Rudd Gave Us the
Shot - For - Shot Styx Video Remake We Did n't Know We Needed '' . Esquire . Jump up ^ `` Jimmy Fallon Sings `` Too Much Time on My Hands '' - Styx `` . Styx .
</item 1>

<item 2>
Too Much Time on My Hands
Styx . External links ( edit ) Songfacts ( hide ) Styx Chuck Panozzo James `` J.Y. '' Young Tommy Shaw Todd Sucherman Lawrence Gowan Ricky Phillips Dennis
DeYoung John Panozzo John `` J.C. '' Curulewski Glen Burtnik Studio albums Styx ( 1972 ) Styx II ( 1973 ) The Serpent Is Rising ( 1973 ) Man of Miracles ( 1974
) Equinox ( 1975 ) Crystal Ball ( 1976 ) The Grand Illusion ( 1977 ) Pieces of Eight ( 1978 ) Cornerstone ( 1979 ) Paradise Theatre ( 1981 ) Kilroy Was Here (
1983 ) Edge of the Century ( 1990 ) Brave New World ( 1999 ) Cyclorama ( 2003 ) The Mission ( 2017 ) Live albums Caught in the Act ( 1984 ) Return to Paradise (
1997 ) Arch Allies : Live at Riverport ( 2000 ) Styx World : Live 2001 ( 2001 ) At the River 's Edge : Live in St.
</item 2>

<item 3>
Closing Time (album)
The songs on Closing Time are often noted for their lyrical content and vary in form . `` Ol ' ' 55 '' narrates the story of a man riding `` lickety splitly ''
in a car and is often seen as a song about escapism , `` like his near - contemporary Bruce Springsteen . '' This theme is also present in `` Old Shoes '' which
narrates another story about `` a footloose young stud hitting the road and semi-sneering '' , particularly in lyrics such as `` your tears can not bind me
anymore '' and `` my heart was not born to be tamed . '' Other lyrics on the album are described as melancholic , particularly `` Lonely '' , `` I Hope That I
Do n't Fall in Love with You '' and `` Grapefruit Moon '' , which are `` both self - conscious and lacklustre . '' The intro to `` Midnight Lullaby '' borrows
lyrics from the English nursery rhyme `` Sing a Song of Sixpence '' . This form of song - writing became a lifelong habit of Waits following the writing of ``
Midnight Lullaby '' , in which he `` assembled lyrics from fragments of oral tradition . ''
</item 3>

<item 4>
For What It's Worth
If I Could Turn Back Time '' `` Just Like Jesse James '' 1990s `` Heart of Stone '' `` You Would n't Know Love '' `` Baby I 'm Yours '' `` The Shoop Shoop Song
( It 's in His Kiss ) '' `` Love and Understanding '' `` Save Up All Your Tears '' `` Love Hurts '' `` Could 've Been You '' `` When Lovers Become Strangers ''
`` Oh No Not My Baby '' `` Whenever You 're Near '' `` Many Rivers to Cross '' `` Walking in Memphis '' `` One by One '' `` Not Enough Love in the World '' ``
The Sun Ai n't Gonna Shine Anymore '' `` Paradise Is Here '' `` Believe '' `` Strong Enough '' `` All or Nothing '' `` Dov'è l'amore '' 2000s `` The Music 's No
Good Without You '' `` Song for the Lonely '' `` Alive Again '' `` A Different Kind of Love Song '' `` When the Money 's Gone '' `` Love One Another '' 2010s ``
You Have n't Seen the Last of Me '' `` Woman 's World '' `` I Hope You Find It '' `` Take It Like a Man '' `` I Walk Alone '' Guest singles
</item 4>

<item 5>
Closing Time (album)
In order to focus on his career , Waits relocated from San Diego to Los Angeles in early 1972 and performed more frequently at The Troubadour , where David
Geffen discovered him performing `` Grapefruit Moon . '' The performance , which `` floored '' Geffen , led Geffen to negotiate with Waits ' manager Cohen , and
Waits signed to Asylum Records within a month . Recording ( edit ) Before recording the album , Waits became friends with his designated producer Jerry Yester
and one afternoon in early 1972 recorded a pre-production tape in Yester 's residence . The instrumentation , recording arrangements , and musicians were also
discussed during this session with Waits making it `` absolutely clear he wanted a standup bass player . '' Drummer John Seiter , guitarist Peter Klimes ,
trumpeter Tony Terran and additional guitarist Shep Cooke were recruited through Yester and through Seiter , jazz bassist Bill Plummer was hired . The main
recording sessions for Closing Time took place at Sunset Sound Recorders in Hollywood , California -- where Buffalo Springfield , Joni Mitchell , Neil Young and
The Doors had previously recorded -- during spring 1972 .
</item 5>

<item 6>
Too Much Time on My Hands
) Regeneration : Volume I & II ( 2011 & 2012 ) Cover albums Big Bang Theory ( 2005 ) Songs `` Best Thing '' ( 1972 ) `` Lady '' ( 1973 ) `` You Need Love '' (
1975 ) `` Lorelei '' ( 1976 ) `` Mademoiselle '' ( 1976 ) `` Crystal Ball '' ( 1977 ) `` Come Sail Away '' ( 1977 ) `` Fooling Yourself ( The Angry Young Man )
'' ( 1978 ) `` Blue Collar Man ( Long Nights ) '' ( 1978 ) `` Sing for the Day '' ( 1979 ) `` Renegade ( 1979 ) `` Babe '' ( 1979 ) `` Why Me '' ( 1980 ) ``
Boat on the River ( 1980 ) `` Borrowed Time '' ( 1980 ) `` Lights '' ( 1980 ) `` First Time '' ( 1980 ) `` The Best of Times '' ( 1981 ) `` Too Much Time on My
Hands '' ( 1981 ) `` Nothing Ever Goes as Planned '' ( 1981 ) `` Rockin ' the Paradise '' ( 1981 ) ``
</item 6>

<item 7>
Too Much Time on My Hands
2 on the Top Rock Tracks chart , and No. 4 on the RPM Top Singles chart of Canada . Contents ( hide ) 1 Personnel 2 In popular culture 3 References 4 External
links Personnel ( edit ) Tommy Shaw -- lead vocals , lead guitar Dennis DeYoung -- keyboards , backing vocals James Young -- rhythm guitar , backing vocals
Chuck Panozzo -- bass John Panozzo -- drums In popular culture ( edit ) The song enjoyed a small revival when The Tonight Show host Jimmy Fallon started talking
about the music video in April 2016 . This culminated with the episode on April 29 , 2016 when Fallon showed a shot - by - shot reenactment of the video with
him and guest Paul Rudd on the show . In this video Fallon plays the part of Dennis DeYoung and Rudd plays Tommy Shaw , with A.D. Miles as James Young , Seth
Herzog as John Panozzo , and Gerard Bradford as Chuck Panozzo . Tommy Shaw has commented positively and said he was impressed with Fallon 's vocals . References
( edit ) Jump up ^ `` Styx '' .
</item 7>

<item 8>
Now That I've Found You: A Collection
Paul McCartney ) -- 4 : 04 ( From the Album `` Within Reach '' by Tony Furtado ) `` I Do n't Believe You 've Met My Baby '' ( Autry Inman ) -- 3 : 10 ( From the
Album `` Slide Rule '' by Jerry Douglas ) `` In the Palm of Your Hand '' ( Ron Block ) -- 3 : 24 ( From the Album `` I Know Who Holds Tomorrow '' by Alison
Krauss & The Cox Family ) `` When You Say Nothing at All '' ( Paul Overstreet , Don Schlitz ) -- 4 : 21 ( From the Album `` Keith Whitley : A Tribute Album ''
performed by Alison Krauss & Union Station ) Personnel ( edit ) Alison Krauss : Vocal , Fiddle , Viola Ron Block : Vocal , Acoustic & Electric Guitars , Banjo
Russ Barenberg , Mike Marshall , Scott Nygaard , Tim Stafford : Guitars Jerry Douglas : Guitars , Dobro Sam Bush , Brent Truitt : Mandolin Stuart Duncan :
Fiddle , Harmonica ,
</item 8>

<item 9>
Closing Time (album)
Packaging ( edit ) Closing Time 's art was designed by Cal Schenkel . Schenkel 's front cover art was inspired by `` Waits ' own idea of how the album should
sound . '' It depicts Waits leaning against a bar - room piano which is furnished with a shot of rye , a bottle of beer , cigarettes , an ashtray and a small
candle with a blue pool table lamp above Waits ' head . The back cover art is minimal and only features a photograph of Waits staring directly into the camera ,
reputedly taken after one of Waits ' performance at The Troubadour . Both photographs were taken by Ed Caraeff . Release ( edit ) Closing Time was released
worldwide by Asylum in March 1973 . The album 's lead single , `` Ol ' ' 55 '' , was released a month before the album for promotion . The single featured the
same song pressed on both sides of the record , with the A-side in mono and the B - side in stereo . Waits ' first national tour coincided with the album 's
release and ran from April to June 1973 .
</item 9>

<item 10>
Too Much Time on My Hands
Too Much Time on My Hands - Wikipedia Too Much Time on My Hands Jump to : navigation , search `` Too Much Time on My Hands '' Single by Styx from the album
Paradise Theatre B - side `` Queen of Spades '' Released March 1981 Format 7 '' Recorded 1980 Length 4 : 31 Label A&M Songwriter ( s ) Tommy Shaw Producer ( s )
Styx Styx singles chronology `` The Best of Times '' ( 1981 ) `` Too Much Time on My Hands '' ( 1981 ) `` Nothing Ever Goes as Planned '' ( 1981 ) `` The Best
of Times '' ( 1981 ) `` Too Much Time on My Hands '' ( 1981 ) `` Nothing Ever Goes as Planned '' ( 1981 ) `` Too Much Time on My Hands '' is the second single
released from Styx 's 1981 triple - platinum album Paradise Theatre . It was written and sung by Tommy Shaw , who also plays the lead guitar solo during the
break in the song . It reached No. 9 on the US Billboard Hot 100 , No. 2 on the Top Rock Tracks chart , and No.
</item 10>

<item 11>
Closing Time (album)
The band consisted of Waits on vocals , acoustic guitar , and piano , Bob Webb on double bass , Rich Phelps on trumpet , and John Forsha on guitar . The tour
started at The Cellar Door in Washington , D.C. with Waits opening for Tom Rush . Then he played at venues such as Max 's Kansas City in New York City and The
Boarding House in San Francisco , opening for Danny O'Keefe , Charlie Rich , Buffalo Bob Smith -- of Howdy Doody -- and John P. Hammond . A second tour ran from
November to December 1973 with Waits opening for Frank Zappa . This tour consisted of Waits on vocals , acoustic guitar , and piano , with Bob Webb on double
bass . In 1999 Elektra Records reissued Closing Time in Europe on limited edition CD , and in 2010 Elektra and Asylum reissued the album on CD and LP ,
respectively .
</item 11>

<item 12>
Closing Time (album)
`` Grapefruit Moon '' 4 : 50 12 . `` Closing Time '' ( instrumental ) 4 : 20 Total length : 45 : 46 Personnel ( edit ) Musicians ( edit ) Tom Waits -- vocals ,
piano , guitar , harmonium , harpsichord , celeste Delbert Bennett -- trumpet Shep Cooke -- guitar , backing vocals on `` Old Shoes ( & Picture Postcards ) ''
Peter Klimes -- guitar , pedal steel guitar on `` Rosie '' Bill Plummer -- double bass John Seiter -- drums ; backing vocals on `` Ol ' 55 '' and `` Rosie ''
Guest musicians ( edit ) Arni Egilsson -- bass guitar on `` Closing Time '' ( Instrumental ) Jesse Ehrlich -- cello on `` Martha '' Tony Terran -- trumpet on ``
Closing Time '' ( Instrumental ) Technical personnel ( edit ) Ed Caraeff -- photography Richie Moore -- additional engineering Cal Schenkel -- design , artwork
Jerry Yester -- production , engineering Chart positions ( edit ) Chart ( 2000 ) Peak position Irish Albums Chart 29 Certifications ( edit ) Region
Certification Certified units / Sales United Kingdom ( BPI ) Gold 100,000 Summaries shipments figures based on certification alone References ( edit ) Jump up ^
`` Releases '' .
</item 12>

<item 13>
Too Much Time on My Hands
You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Too_Much_Time_on_My_Hands&oldid=836493612 '' Categories :
1981 singles Styx ( band ) songs Songs written by Tommy Shaw A&M Records singles 1980 songs 1980s rock song stubs Hidden categories : Articles with hAudio
microformats All stub articles Talk Contents About Wikipedia Add links This page was last edited on 15 April 2018 , at 03 : 30 . About Wikipedia
</item 13>

<item 14>
Lord Have Mercy on the Working Man
Dying '' T-R-O-U-B-L-E `` Lord Have Mercy on the Working Man '' `` Can I Trust You with My Heart '' `` T-R-O-U-B-L-E '' `` Looking Out for Number One '' ``
Worth Every Mile '' Ten Feet Tall and Bulletproof `` Foolish Pride '' `` Ten Feet Tall and Bulletproof '' `` Between an Old Memory and Me '' `` Tell Me I Was
Dreaming '' Greatest Hits : From the Beginning `` Sometimes She Forgets '' `` Only You ( And You Alone ) '' The Restless Kind `` More Than You 'll Ever Know ''
`` Where Corn Do n't Grow '' `` She 's Going Home with Me '' `` Helping Me Get Over You '' ( With Lari White ) `` Still in Love with You '' No More Looking over
My Shoulder `` If I Lost You '' `` No More Looking Over My Shoulder '' `` Start the Car '' Down the Road I Go `` Best of Intentions '' `` It 's a Great Day to
Be Alive '' `` Love of a Woman '' `` Modern Day Bonnie and Clyde '' Strong Enough `` Strong Enough to Be Your Man '' `` Country Ai n't Country '' My Honky Tonk
History `` The Girl 's Gone Wild '' ``
</item 14>

<item 15>
Closing Time (album)
See media help . Closing Time features an eclectic mix of musical styles . Songs such as `` Ol ' 55 '' , with its `` gentle slipnote piano chords '' , and ``
Old Shoes '' , `` a country - rock waltz that picked up the feel of ' Ol ' 55 ' '' , are usually considered folk - like . Other songs such as `` Virginia Avenue
'' , `` Midnight Lullaby '' , whose outro features an instrumental segment of the nursery rhyme `` Hush Little Baby '' , and `` Grapefruit Moon '' reveal a
quieter , more jazz - like temperament . `` Ice Cream Man '' is often noted as being the most `` up - tempo '' song of the album , whereas `` Lonely '' is toned
- down and slow - paced . The sophisticated piano melodies are often accompanied by trumpets , typical of the jazz sound that Waits originally designated for
the album . Noticeable string arrangements are also featured on the album , on `` Martha '' and the final song `` Closing Time '' , the latter being purely
instrumental . The songs on Closing Time are often noted for their lyrical content and vary in form .
</item 15>

<item 16>
Too Much Time on My Hands
Louis ( 2002 ) 21st Century Live ( 2003 ) One with Everything : Styx and the Contemporary Youth Orchestra ( 2006 ) The Grand Illusion / Pieces of Eight - Live (
2012 ) Live at the Orleans Arena , Las Vegas ( 2015 ) Compilations Best of Styx ( 1977 ) Lady ( 1980 ) Styx Classics Volume 15 ( 1987 ) Styx Radio - Made Hits
1975 - 1991 ( 1991 ) Greatest Hits ( 1992 ) Greatest Hits ( 1995 ) Styx Greatest Hits Part 2 ( 1996 ) The Best of Times : The Best of Styx ( 1997 ) Best of Styx
1973 - 1974 ( 1999 ) Extended Versions ( 2000 ) Singles Collection ( 2000 ) Styx Yesterday & Today ( 2001 ) 20th Century Masters ( 2002 ) Rockers ( 2003 ) Come
Sail Away -- The Styx Anthology ( 2004 ) The Complete Wooden Nickel Recordings ( 2005 ) Regeneration : Volume I & II ( 2011 & 2012 ) Cover albums
</item 16>

<item 17>
Closing Time (album)
Yester fronted production and the sessions were held almost immediately after Waits ' record deal , and were described `` quick and efficient . '' Waits was ``
nervous , but confident enough in his own material '' during the beginning of the sessions ; however , as the sessions progressed , Waits and Yester `` were
pulling against each other '' over the direction which the album would take , with Waits wanting a jazz - laden record and Yester more focused on producing a
folk - based album . Despite this , Waits was `` absolutely communicative '' with his fellow musicians , articulating his direction and using metaphors to
describe how he wanted the songs to sound . The sessions took a total of ten days , with the first two days focusing on `` getting used to ( the studio ) . ''
Both Waits and Yester wanted to record during the evening , but as no slots were available , it was recorded through the morning and afternoon `` from ten to
five every day . '' During the recording of `` Ol ' ' 55 '' , Seiter contributed backing vocals and `` came up with a perfect harmony line that started faintly
before the chorus even began . ''
</item 17>

<item 18>
Closing Time (album)
Bawlers & Bastards Notable songs `` Ol ' ' 55 '' `` Tom Traubert 's Blues '' `` The Piano Has Been Drinking ( Not Me ) ( An Evening with Pete King ) '' ``
Somewhere '' `` Christmas Card from a Hooker in Minneapolis '' `` Romeo Is Bleeding '' `` Kentucky Avenue '' `` Heartattack and Vine '' `` Jersey Girl '' ``
Jockey Full of Bourbon '' `` Downtown Train '' `` Way Down in the Hole '' `` Young at Heart '' `` Bad as Me '' `` Back in the Crowd '' Tours Real Gone Tour The
Orphans Tour Glitter and Doom Tour Related articles Discography Kathleen Brennan Greg Cohen Bones Howe Rickie Lee Jones Marc Ribot Larry Taylor Chuck E. Weiss
Step Right Up : The Songs of Tom Waits New Coat of Paint Tom Waits for No One Portal : Rock music Commons : Tom Waits Retrieved from ``
https://en.wikipedia.org/w/index.
</item 18>

<item 19>
Too Much Time on My Hands
Planned '' ( 1981 ) `` Rockin ' the Paradise '' ( 1981 ) `` Snowblind '' ( 1981 ) `` Mr. Roboto '' ( 1983 ) `` Do n't Let It End '' ( 1983 ) `` High Time '' (
1983 ) `` Music Time '' / `` Heavy Metal Poisoning '' ( 1984 ) `` Love Is the Ritual '' ( 1990 ) `` Show Me the Way '' ( 1991 ) `` Love at First Sight '' ( 1991
) `` Paradise '' ( 1997 ) `` On My Way '' ( 1997 ) `` Waiting for Our Time '' ( 2003 ) `` I Am the Walrus '' ( 2003 ) `` Ca n't Stop Rockin ' '' ( 2009 ) ``
Gone Gone Gone '' ( 2017 ) Related articles Discography Book This 1980s rock song - related article is a stub . You can help Wikipedia by expanding it .
</item 19>

<item 20>
For What It's Worth
Entertainment.time.com . Retrieved 2016 - 09 - 30 . Jump up ^ `` Oui 3 '' . Blair Booth Music . Retrieved 6 April 2016 . Jump up ^ `` Oui 3 '' . Official Charts
. Retrieved 6 April 2016 . Jump up ^ `` EXCLUSIVE ! Haley Reinhart Covering The ' 60s Classic For What It 's Worth Is As Chilling As Our Current Political
Climate ! Listen ! '' . PerezHilton . August 10 , 2017 . Retrieved August 10 , 2017 . External links ( edit ) Reasontorock analysis of song Lyrics of this song
at MetroLyrics Buffalo Springfield Richie Furay Dewey Martin Jim Messina Stephen Stills Neil Young Bruce Palmer Studio albums Buffalo Springfield Buffalo
Springfield Again Last Time Around Compilations and box sets Retrospective : The Best of Buffalo Springfield Buffalo Springfield ( compilation album ) Buffalo
Springfield ( box set ) Songs `` For What It 's Worth '' `` Sit Down , I Think I Love You '' `` Mr.
</item 20>
=== END ITEM id=524691f071760475 ===

=== ITEM id=92f4469480e2c293 ===
Gold sentences and facts:
Sentence 0: After their plane crashes in the woods , Dr. Meredith Grey ( Ellen Pompeo ) , Dr. Lexie Grey ( Chyler Leigh ) , Dr. Cristina Yang ( Sandra Oh ) , Dr. Arizona Robbins ( Jessica Capshaw ) , Dr. Derek Shepherd ( Patrick Dempsey ) , and Dr. Mark Sloan ( Eric Dane ) desperately fight to stay alive . Meredith is relatively unscathed , while the rest have serious injuries : the pilot , Jerry ( James LeGros ) , has a major spine injury , and Yang dislocates her arm . Robbins ' femur is broken and sticking through the skin , Sloan has serious internal injuries ; though initially adrenaline keeps him on his feet . Shepherd is sucked out the side of the plane and awakens alone in the wood ; his mangled hand having been pushed through the door of the plane . However , none are in as bad shape as Lexie , who is crushed under a piece of the plane . While Meredith searches for Shepherd , Yang and Sloan try to move the debris off Lexie . Eventually , the two realize that they can not save her , so Sloan holds her hand while she dies , telling her that he loves her . As Sloan tells her of the life the two were meant to have together , Lexie dies with a smile on her face just as Meredith and Yang are approaching .
  Fact 0.0: After their plane crashes in the woods, six doctors desperately fight to stay alive.
  Fact 0.1: Dr. Meredith Grey is played by Ellen Pompeo.
  Fact 0.2: Dr. Lexie Grey is played by Chyler Leigh.
  Fact 0.3: Dr. Cristina Yang is played by Sandra Oh.
  Fact 0.4: Dr. Arizona Robbins is played by Jessica Capshaw.
  Fact 0.5: Dr. Derek Shepherd is played by Patrick Dempsey.
  Fact 0.6: Dr. Mark Sloan is played by Eric Dane.
  Fact 0.7: Meredith is relatively unscathed.
  Fact 0.8: The other doctors have serious injuries.
  Fact 0.9: The pilot, Jerry (played by James LeGros), has a major spine injury.
  Fact 0.10: Yang dislocates her arm.
  Fact 0.11: Robbins' femur is broken and sticking through the skin.
  Fact 0.12: Sloan has serious internal injuries.
  Fact 0.13: Initially, adrenaline keeps Sloan on his feet.
  Fact 0.14: Shepherd is sucked out the side of the plane and awakens alone in the woods.
  Fact 0.15: Shepherd's mangled hand was pushed through the door of the plane.
  Fact 0.16: No one is in as bad shape as Lexie.
  Fact 0.17: Lexie is crushed under a piece of the plane.
  Fact 0.18: While Meredith searches for Shepherd, Yang and Sloan try to move the debris off Lexie.
  Fact 0.19: Eventually, Yang and Sloan realize they cannot save Lexie.
  Fact 0.20: Sloan holds Lexie's hand while she dies.
  Fact 0.21: Sloan tells Lexie that he loves her.
  Fact 0.22: Sloan tells Lexie about the life the two were meant to have together.
  Fact 0.23: Lexie dies with a smile on her face.
  Fact 0.24: Meredith and Yang are approaching just as Lexie dies.
Sentence 1: `` Flight '' is the twenty - fourth and final episode of the eighth season of the American television medical drama Grey 's Anatomy , and the show 's 172nd episode overall . It was written by series creator Shonda Rhimes , and directed by Rob Corn . The episode was originally broadcast on the American Broadcasting Company ( ABC ) in the United States on May 17 , 2012 . In the episode , six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive , but Dr. Lexie Grey ( Chyler Leigh ) ultimately dies . Other storylines occur in Seattle where Dr. Richard Webber ( James Pickens , Jr . ) plans his annual dinner for the departing residents , Dr. Owen Hunt ( Kevin McKidd ) fires Dr. Teddy Altman ( Kim Raver ) , and Dr. Miranda Bailey ( Chandra Wilson ) gets engaged .
  Fact 1.0: 'Flight' is the twenty-fourth and final episode of the eighth season of the American television medical drama Grey's Anatomy.
  Fact 1.1: 'Flight' is the show's 172nd episode overall.
  Fact 1.2: 'Flight' was written by series creator Shonda Rhimes.
  Fact 1.3: 'Flight' was directed by Rob Corn.
  Fact 1.4: 'Flight' was originally broadcast on the American Broadcasting Company (ABC) in the United States on May 17, 2012.
  Fact 1.5: In the episode, six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive.
  Fact 1.6: In the episode, Dr. Lexie Grey (played by Chyler Leigh) ultimately dies.
  Fact 1.7: Other storylines occur in Seattle.
  Fact 1.8: Dr. Richard Webber (played by James Pickens, Jr.) plans his annual dinner for the departing residents.
  Fact 1.9: Dr. Owen Hunt (played by Kevin McKidd) fires Dr. Teddy Altman (played by Kim Raver).
  Fact 1.10: Dr. Miranda Bailey (played by Chandra Wilson) gets engaged.

Retrieved items:
<item 1>
Flight (Grey's Anatomy)
Mark Sloan ) 's . `` Flight '' earned Rhimes an NAACP Image Award nomination and it was also nominated under several categories of Entertainment Weekly 's
finale awards . Upon its initial airing , the episode was viewed in the United States by 11.44 million people , garnered a 4.1 / 11 Nielsen rating / share in
the 18 -- 49 demographic , ranking fourth for the night in terms of viewership , and registering as Thursday 's highest - rated drama . Contents ( hide ) 1 Plot
2 Production 3 Reception 4 References 5 External links Plot ( edit ) After their plane crashes in the woods , Dr. Meredith Grey ( Ellen Pompeo ) , Dr. Lexie
Grey ( Chyler Leigh ) , Dr. Cristina Yang ( Sandra Oh ) , Dr. Arizona Robbins ( Jessica Capshaw ) , Dr. Derek Shepherd ( Patrick Dempsey ) , and Dr. Mark Sloan
( Eric Dane ) desperately fight to stay alive .
</item 1>

<item 2>
Flight (Grey's Anatomy)
In the episode , six doctors from Seattle Grace Mercy West Hospital who are victims of an aviation accident fight to stay alive , but Dr. Lexie Grey ( Chyler
Leigh ) ultimately dies . Other storylines occur in Seattle where Dr. Richard Webber ( James Pickens , Jr . ) plans his annual dinner for the departing
residents , Dr. Owen Hunt ( Kevin McKidd ) fires Dr. Teddy Altman ( Kim Raver ) , and Dr. Miranda Bailey ( Chandra Wilson ) gets engaged . The episode marked
Leigh 's and Raver 's final appearance to the series . Exterior filming of the accident took place at Big Bear Lake , California . Jason George reprised his
role as a guest star , whereas James LeGros made his first appearance . The episode opened to mixed reviews from television critics , with some criticizing the
death of Lexie , but praising Leigh 's performance , in addition to Ellen Pompeo ( Dr. Meredith Grey ) 's and Eric Dane ( Dr. Mark Sloan ) 's .
</item 2>

<item 3>
Flight (Grey's Anatomy)
`` ' Grey 's Anatomy ' recap : Major death in season finale ' Flight ' '' . Digital Spy . Nat Mags . Retrieved May 22 , 2012 . Jump up ^ Stransky , Tanner ( May
18 , 2012 ) . `` ' Grey 's Anatomy ' season finale recap : A Grey Goes Down '' . Entertainment Weekly . Time Inc . Retrieved May 22 , 2012 . Jump up ^ Bierly ,
Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Chyler Leigh , ... TV Season Finale Awards : YOUR 2012 Winners ! Photo 9 of 20 '' . Entertainment Weekly . Time
Inc . Retrieved June 17 , 2012 . Jump up ^ Bierly , Mandi ( May 29 , 2012 ) . `` Grey 's Anatomy , Ellen Pompeo TV Season Finales TV Season Finale Awards : YOUR
2012 Winners ! Photo 12 of 20 '' . Entertainment Weekly . Time Inc . Retrieved June 18 , 2012 .
</item 3>

<item 4>
Flight (Grey's Anatomy)
Lexie 's death devastates Meredith , who is still desperately trying to find her husband . Eventually , she and Shepherd reunite and they fix his hand as best
as they can . Meanwhile , back at Seattle Grace Mercy West Hospital , no one is aware of what has happened to the other doctors . Dr. Richard Webber ( James
Pickens , Jr . ) prepares the annual dinner for the departing residents , which Dr. Alex Karev ( Justin Chambers ) , Dr. Jackson Avery ( Jesse Williams ) , and
Dr. April Kepner ( Sarah Drew ) are dreading . Avery makes the choice to take a job offer at Tulane Medical Center , and he and Kepner share a moment . Dr. Ben
Warren ( Jason George ) and Dr. Miranda Bailey ( Chandra Wilson ) decide to get married , even though Warren is going to start his surgical internship in Los
Angeles . After realizing Dr. Teddy Altman ( Kim Raver ) was offered a chief position at United States Army Medical Command ( MEDCOM ) and is refusing to leave
Seattle out of loyalty , Dr.
</item 4>

<item 5>
Flight (Grey's Anatomy)
Mark Sloan ( Eric Dane ) desperately fight to stay alive . Meredith is relatively unscathed , while the rest have serious injuries : the pilot , Jerry ( James
LeGros ) , has a major spine injury , and Yang dislocates her arm . Robbins ' femur is broken and sticking through the skin , Sloan has serious internal
injuries ; though initially adrenaline keeps him on his feet . Shepherd is sucked out the side of the plane and awakens alone in the wood ; his mangled hand
having been pushed through the door of the plane . However , none are in as bad shape as Lexie , who is crushed under a piece of the plane . While Meredith
searches for Shepherd , Yang and Sloan try to move the debris off Lexie . Eventually , the two realize that they can not save her , so Sloan holds her hand
while she dies , telling her that he loves her . As Sloan tells her of the life the two were meant to have together , Lexie dies with a smile on her face just
as Meredith and Yang are approaching . Lexie 's death devastates Meredith , who is still desperately trying to find her husband .
</item 5>

<item 6>
Flight (Grey's Anatomy)
Owen Hunt ( Kevin McKidd ) , the chief of surgery , fires her to free her from the hospital where her husband died . As the episode ends , Hunt picks up his
messages to discover the surgical team never made it to Boise . The residents , finally excited to celebrate at Webber 's dinner , are left waiting for their
stranded friends . The remaining crash survivors are left struggling to stay awake as their last match goes out . In the closing monologue , Meredith repeats
the opening to the speech that Webber gave in the pilot episode of the series . Production ( edit ) `` It was so hard . It was physically and emotionally
challenging because you 're constantly at extremely high stakes . The physicality for Cristina , she had to do a lot of things with one arm , and I had to do a
lot of things with one shoe . You 're running around the mountain with one shoe and one arm basically and doing things that way . And it 's like we 've had this
cushy time on stages and in the hospital . But being out in the open on the side of a mountain was exhilarating ; you can not beat location work .
</item 6>

<item 7>
Flight (Grey's Anatomy)
Jump up ^ Writer : Rhimes , Shonda . Director : Corn , Rob ( May 17 , 2012 ) . `` Flight '' . Grey 's Anatomy . Season 8 . American Broadcasting Company . Jump
up ^ `` Season 8 , Episode : 24 `` Flight '' Music `` . TV Fanatic . SheKnows Entertainment . Retrieved July 22 , 2012 . Jump up ^ Dos Santos , Kristin ( May 1
, 2012 ) . `` Spoiler Chat Daily : American Horror Story Season Two Scoop ! Plus , Grey 's , True Blood and More ! '' . E ! Online . NBCUniversal . Retrieved
July 21 , 2012 . Jump up ^ Hilton , Perez ( June 24 , 2010 ) . `` Chyler Leigh Describes Filming Deets Behind Grey 's Anatomy Death ! '' . PerezHilton.com .
Retrieved July 21 , 2012 . Jump up ^ Goldberg , Lesley ( April 26 , 2012 ) .
</item 7>

<item 8>
Flight (Grey's Anatomy)
I mean , how awful was it to watch one of Grey 's longest - running characters pass away so quickly -- and rather unceremoniously ? I get that Ms. Rhimes had to
do what she had to do -- and every show needs to be shaken up once in a while -- but I do n't love that Lexie was the one to die . Could it have been someone
less important somehow ? I guess it would have been too obvious to do Kepner . And you probably just do n't kill off a hottie like Mark Sloan , right ? ''
Stransky also complained about Robbins ' screams at the beginning of the episode , but enjoyed Bailey 's story . In an Entertainment Weekly poll that judged all
the television season finales of the year , Lexie 's death was voted the `` Top Tissue Moment '' , while Robbins ' injured leg and Shepherd 's mangled hand were
voted the `` Most Disturbing Image '' . The ending of the episode was also considered as the `` Best Ending to an Otherwise So - So Season '' .
</item 8>

<item 9>
Flight (Grey's Anatomy)
Grey 's Anatomy has once again managed to shock with its season finale . '' While she appreciated the `` realism and authenticity that Grey 's is known for '' ,
she found the episode was `` almost too much '' as it was `` extremely gory and difficult to watch , initially because of the grisly wounds '' but later because
of the `` heavy and emotional things that transpired '' . She thought Pompeo gave one of her best performances when her character learned that her sister was
dead . Digital Spy 's Ben Lee found Leigh 's and Dane 's performances `` phenomenal '' and added that he had probably never seen a better performance from Dane
. He described the moment the two actors shared as `` truly poignant '' . To him , Lexie 's death felt like a finale , which was thus too early . As for what
was happening in Seattle Grace , he thought it was `` a bit pointless '' and `` uninteresting '' except Altman 's departure , which he deemed `` the most
significant moment at the hospital '' . Entertainment Weekly 's Tanner Stransky commented of Lexie 's death : `` It was an intense death .
</item 9>

<item 10>
Flight (Grey's Anatomy)
Everybody was very accommodating -- the crew , cast . And I opted to stay underneath ( the wreckage ) for the most part over two days rather than trying to get
in and out . '' In regard to the episode , Rhimes commented before it originally aired that it was difficult to write , largely because of the death of a main
character . She compared it to writing the season six finale , by explaining that the former was `` more painful '' to write . After the episode aired , Rhimes
repeated in a tweet that it was hard for her to write the finale , adding : `` I did not enjoy it . It made me sick and it made me sad . '' Rhimes also
explained the departure of Leigh , whose character died after the plane crash , by saying that the two came to an agreement on the decision to kill Lexie ,
after extensive discussion . Speaking of Raver 's departure whose character left Seattle Grace for MEDCOM , Rhimes elaborated that Raver was offered a contract
renewal , but declined . Reception ( edit ) Chyler Leigh 's performance was deemed `` phenomenal '' .
</item 10>
=== END ITEM id=92f4469480e2c293 ===

=== ITEM id=d43be5bfd0a10dd6 ===
Gold sentences and facts:
Sentence 0: Pinhead Gunpowder is an American punk rock band that formed in East Bay, California, in 1990.
  Fact 0.0: Pinhead Gunpowder is an American punk rock band.
  Fact 0.1: Pinhead Gunpowder formed in East Bay, California, in 1990.
Sentence 1: Billie Joe Armstrong (born February 17, 1972) is an American musician, singer, songwriter and actor who is best known as the lead vocalist, primary songwriter, and guitarist of the punk rock band Green Day, which he co-founded with Mike Dirnt.
  Fact 1.0: Billie Joe Armstrong was born on February 17, 1972.
  Fact 1.1: Billie Joe Armstrong is an American musician, singer, songwriter and actor.
  Fact 1.2: Billie Joe Armstrong is best known as the lead vocalist, primary songwriter, and guitarist of the punk rock band Green Day.
  Fact 1.3: Billie Joe Armstrong co-founded Green Day with Mike Dirnt.

Retrieved items:
<item 1>
Carry the Banner
Carry the Banner is the third EP by the Berkeley, California-based punk rock band Pinhead Gunpowder.

 Originally released on 10" vinyl in December 1994 through Too Many Records, the EP was reissued on CD by Lookout Records shortly after as the initial vinyl
pressing sold out quickly.

 It was the group's first release to feature Jason White on guitar/vocals, replacing Sarah Kirsch, who left the band in 1994 due to differences with Billie Joe
Armstrong after his main band Green Day signed to major label Reprise Records.
</item 1>

<item 2>
Recess Records
Recess Records is an independent record label founded in 1989 with the release of F.Y.P's "Extra Credit", an 11 song 7-inch record.

 Label founder Todd Congelliere (frontman for F.Y.P and Toys That Kill) originally created the label as a vehicle to release F.Y.P's material.

 Congelliere promoted "Extra Credit" by running classified ads in Berkeley based Maximum Rocknroll fanzine and going to skateboard contests.

 He quickly sold his initial pressing of 500 copies.

 In between touring the U.S., Europe, and Japan, Congelliere began releasing records for fellow punk rock and DIY bands, eventually having a roster of close to
20 artists on his label.

 Pinhead Gunpowder, fronted by Green Day frontman Billie Joe Armstrong, announced in April 2008 that a new 7" single from the band would be released on Recess
Records in late May 2008.
</item 2>

<item 3>
List of the Smashing Pumpkins band members
The Smashing Pumpkins are an alternative rock band formed in Chicago, Illinois in 1988.

 The band was formed by guitarist/vocalist Billy Corgan and guitarist James Iha after the demise of Corgan's first band, The Marked.

 Since its inception, The Smashing Pumpkins has gone through multiple line-up changes, with Corgan the only consistent member.
</item 3>

<item 4>
Bill Schneider (musician)
William 'Bill' Schneider (born June 17) is an American musician.

 He has played bass in the punk rock band Pinhead Gunpowder since 1990, as well as providing vocals and writing the lyrics to the song "Backyard Flames".

 He has also been in many other bands such as The Influents, Monsula and Uranium 9v, Sawhorse and The Skinflutes.

 Bill was worked as bass tech during the Nimrod era for Mike Dirnt, Green Day's and as guitar tech on their albums "Nimrod" and "Warning", American Idiot, 21st
Century Breakdown, Uno Dos Tres, Revolution Radio and was their day to day manager from 2003-2012 for their "American Idiot" and 21st Century Breakdown tours
through Uno Dos Tres.

 He also owned "Broken Guitars", a guitar shop in Oakland, California with Billie Joe Armstrong.

 Bill Still works on the sidelines with the band as well as in the studio.
</item 4>

<item 5>
Billie Joe Armstrong
Billie Joe Armstrong (born February 17, 1972) is an American musician, singer, songwriter and actor who is best known as the lead vocalist, primary songwriter,
and guitarist of the punk rock band Green Day, which he co-founded with Mike Dirnt.

 He is also a guitarist and vocalist for the punk rock band Pinhead Gunpowder and provides lead vocals for Green Day's side projects Foxboro Hot Tubs and The
Network.
</item 5>

<item 6>
Jason White (musician)
Jason White (born November 11, 1973) is an American musician, best known as the current touring guitarist for the American punk rock band Green Day.

 He has played as a touring member of Green Day since 1999.

 However, in 2012, he was promoted to being an official member of the band before demoting himself back to his touring guitarist role in 2016.

 He is also the guitarist/vocalist for the Californian punk band Pinhead Gunpowder, lead guitarist/lead vocalist for California, and co-founder of Adeline
Records alongside Billie Joe Armstrong.
</item 6>

<item 7>
Daryl Palumbo
Daryl Palumbo (born February 10, 1979) is an American musician, originally from Elmira, New York.

 He is the frontman of the bands Glassjaw, Head Automatica and Color Film.

 As a youth he was a member of the Long Island straight edge band "XbustedX."

 In 1993 he met guitarist Justin Beck, who would become his good friend.

 Together they formed Glassjaw.
</item 7>

<item 8>
The entries profile rock, punk, and metal albums, bands, and musicians. Fuel’s *Puppet Strings* (2014) reunited singer Brett Scallions but featured none of the
prior album’s recording personnel. Jizzy Pearl sang on Quiet Riot’s *10* and L.A. Guns’ *Shrinking Violet*. Other subjects include J. Geils Band, Green Day side
projects and collaborators, Glassjaw and Daryl Palumbo, Clearview 77, Sons of Abraham,
</item 8>

<item 9>
Head Automatica
Head Automatica is an American rock band from Long Island, New York fronted by Daryl Palumbo (also of Glassjaw).
</item 9>

<item 10>
Mike Byrne (musician)
Michael William Byrne (born February 6, 1990) is a drummer who was a member of the band The Smashing Pumpkins.

 When Pumpkins frontman Billy Corgan called for rehearsals to replace Jimmy Chamberlin, Byrne auditioned and was chosen out of thousands of applicants.

 He played drums in Sky Saxon tribute band Spirits in the Sky for 6 shows in August 2009, along with Corgan, Kerry Brown, Kevin Dippold, Mark Tulin, Linda
Strawberry, Ysanne Spevack, Mark Weitz, and Dave Navarro, and also performs drums on the ongoing Pumpkins 44-song project, "Teargarden by Kaleidyscope".

 As a part of "Teargarden", Mike contributed drumming duties on "Oceania", the Pumpkins' eighth full-length album.

 On April 17, 2010, Byrne played his first show under the Smashing Pumpkins moniker in celebration of Record Store Day.
</item 10>

<item 11>
Jimmy Chamberlin
James Joseph Chamberlin (born June 10, 1964) is an American drummer and record producer.

 He is best known as the drummer for the alternative rock band The Smashing Pumpkins.

 Following the 2000 breakup of the band, Chamberlin joined Pumpkins frontman Billy Corgan in the supergroup Zwan and also formed his own group, the Jimmy
Chamberlin Complex.

 In 2005, Chamberlin joined Corgan in reforming The Smashing Pumpkins; he eventually left the group in March 2009, though he returned again in 2015 for a summer
tour.

 He performed in the group Skysaw until 2012.

 He is currently active under the Jimmy Chamberlin Complex name.

 In addition to his current work as CEO, Chamberlin has joined Chicago jazz saxophonist Frank Catalano for a string of 2013–15 performances in the Chicago area.

 An EP by Catalano and Chamberlin "Love Supreme Collective - EP" was released on the 29th of July 2014.
</item 11>

<item 12>
Kick Over the Traces
Kick Over the Traces is a compilation album by the American punk rock band Pinhead Gunpowder.

 The album contains tracks from Pinhead Gunpowder releases since the band formed in 1990.

 The album was released through Recess Records on June 16, 2009.

 The Japanese edition features a second disc recorded live at 924 Gilman Street on February 10, 2008, and features different cover art.
</item 12>

<item 13>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 13>

<item 14>
Billy Corgan
William Patrick "Billy" Corgan Jr. (born March 17, 1967) is an American musician, songwriter, producer, poet, and entrepreneur.

 He is best known as the lead singer, primary songwriter, guitarist, and sole permanent member of The Smashing Pumpkins.

 Formed by Corgan and guitarist James Iha in Chicago, Illinois, in 1988, the band quickly gained steam with the addition of bassist D'arcy Wretzky and drummer
Jimmy Chamberlin.

 Strong album sales and large-scale tours propelled the band's increasing fame in the 1990s until their break-up in 2000.

 Corgan started a new band called Zwan, and after their quick demise, he released a solo album ("TheFutureEmbrace") and a collection of poetry ("Blinking with
Fists") before setting his sights on reforming Smashing Pumpkins.
</item 14>

<item 15>
Compulsive Disclosure
Compulsive Disclosure is the second compilation album by the American punk rock band Pinhead Gunpowder.

 It was released on October 21, 2003, through Lookout!

 Records.

 The album features songs from the group's eponymously titled 2000 EP, the "Dillinger Four / Pinhead Gunpowder" split EP, the "8 Chords, 328 Words" EP and also
features re-recorded versions of the songs "2nd Street" and "At Your Funeral" (originally from "Dillinger Four / Pinhead Gunpowder").

 "Compulsive Disclosure" was re-released on CD and vinyl through Recess Records on February 12, 2010, with two unreleased tracks, "Salting Agents" and "El Lasso
Grappo".
</item 15>

<item 16>
Pinhead Gunpowder
Pinhead Gunpowder is an American punk rock band that formed in East Bay, California, in 1990.

 The band currently consists of Aaron Cometbus (drums, lyrics), Bill Schneider (bass), Billie Joe Armstrong (guitar, vocals) and Jason White (guitar, vocals).

 The band's name comes from a brand of "high octane" green tea served at the Arcata co-op and discovered by Aaron Cometbus during one of his many dumpster
diving adventures.
</item 16>

<item 17>
The Suicide File
The Suicide File was an American hardcore punk band from Boston, Massachusetts that formed in April 2001.

 The band wrote songs with a mostly political message, although many songs also dealt with social and personal problems.

 Most of the band's output was released on the Southern California-based hardcore label Indecision Records.

 The band reunited in June 2006 to embark on their first European Tour.

 Members of the bands are or have been affiliated with The Hope Conspiracy, Death By Stereo, When Tigers Fight, Adamantium, Give Up the Ghost/American
Nightmare, Clouds, Panic and many more.

 Most of these are bands with whom Alexander has drummed for short periods of time.

 Dave Weinberg was also known for his frequent collaborations and duets with Julie Ecker and James "Boom Boom" Auclair (cf. unpublished correspondence with the
artists).

 Despite their short tenure, The Suicide File continues to be revered within the hardcore punk community for their musical output and lasting impression on the
flourishing Boston hardcore scene.

 The band since 2006 has played a small number of successfully sized reunion sets.
</item 17>

<item 18>
Green Day related projects
Since 1991, some members of punk band Green Day have branched out past their "main band" and have started other projects with other musicians and have released
full-length albums and several EPs.

 Notable related projects of Green Day include Billie Joe Armstrong's Pinhead Gunpowder (which also featured Green Day's other guitarist Jason White), The
Frustrators in which Mike Dirnt plays bass, and The Network which many speculate has all three members of Green Day, although under stagenames.
</item 18>

<item 19>
Pinhead Gunpowder (2008 EP)
Pinhead Gunpowder (also known by fans as the West Side Highway EP) is the second eponymously titled extended play by the American punk rock band Pinhead
Gunpowder.

 It was released on August 19, 2008, through Recess Records, the group's first release on Recess.

 "Pinhead Gunpowder" marked the band's first new release in over 5 years.

 The first pressings of the extended play were on green and blue vinyl.

 All of the tracks were rereleased on the 2009 compilation "Kick Over the Traces".
</item 19>

<item 20>
Beasts of Bourbon
Beasts of Bourbon are an Australian alternative rock, blues rock band formed in August 1983, with James Baker on drums (ex-Hoodoo Gurus), Spencer P. Jones on
guitar (The Johnnys), Tex Perkins on vocals (Dum Dums), Kim Salmon on guitar and Boris Sujdovic on bass guitar (both ex-The Scientists).

 Except for mainstays, Jones and Perkins, the line-up has changed as the group splintered and reformed several times.

 Their debut album, "The Axeman's Jazz" (July 1984), was the best selling Australian alternative rock album for 1984.

 Their debut single, "Psycho", is a cover version of the Leon Payne original, and was the best selling Australian alternative rock single for that year.

 However the group disbanded by mid-1985 and each member pursued other musical projects.

 They reformed in 1987 and issued a second album, "Sour Mash", in December 1988 on Red Eye Records.

 According to rock music historian, Ian McFarlane, it "virtually redefined the parameters of guitar-based rock'n'roll.
</item 20>
=== END ITEM id=d43be5bfd0a10dd6 ===
