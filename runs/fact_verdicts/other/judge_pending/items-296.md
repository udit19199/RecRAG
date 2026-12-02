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

=== ITEM id=6c364dabbd16ab42 ===
Gold sentences and facts:
Sentence 0: `` For What It 's Worth ( Stop , Hey What 's That Sound ) '' ( often referred to as simply `` For What It 's Worth '' ) is a song written by Stephen Stills . It was performed by Buffalo Springfield , recorded on December 5 , 1966 , and released as a single on Atco Records in January 1967 . The single peaked at number seven on the Billboard Hot 100 chart . This song is currently ranked number 63 on Rolling Stone 's list of The 500 Greatest Songs of All Time as well as the eighth best song of 1967 by Acclaimed Music .
  Fact 0.0: 'For What It's Worth (Stop, Hey What's That Sound)' is often referred to as simply 'For What It's Worth'.
  Fact 0.1: 'For What It's Worth' is a song.
  Fact 0.2: 'For What It's Worth' was written by Stephen Stills.
  Fact 0.3: 'For What It's Worth' was performed by Buffalo Springfield.
  Fact 0.4: 'For What It's Worth' was recorded on December 5, 1966.
  Fact 0.5: 'For What It's Worth' was released as a single on Atco Records in January 1967.
  Fact 0.6: The 'For What It's Worth' single peaked at number seven on the Billboard Hot 100 chart.
  Fact 0.7: 'For What It's Worth' is currently ranked number 63 on Rolling Stone's list of The 500 Greatest Songs of All Time.
  Fact 0.8: 'For What It's Worth' is the eighth best song of 1967 according to Acclaimed Music.

Retrieved items:
<item 1>
Closing Time (album)
See media help . Closing Time features an eclectic mix of musical styles . Songs such as `` Ol ' 55 '' , with its `` gentle slipnote piano chords '' , and ``
Old Shoes '' , `` a country - rock waltz that picked up the feel of ' Ol ' 55 ' '' , are usually considered folk - like . Other songs such as `` Virginia Avenue
'' , `` Midnight Lullaby '' , whose outro features an instrumental segment of the nursery rhyme `` Hush Little Baby '' , and `` Grapefruit Moon '' reveal a
quieter , more jazz - like temperament . `` Ice Cream Man '' is often noted as being the most `` up - tempo '' song of the album , whereas `` Lonely '' is toned
- down and slow - paced . The sophisticated piano melodies are often accompanied by trumpets , typical of the jazz sound that Waits originally designated for
the album . Noticeable string arrangements are also featured on the album , on `` Martha '' and the final song `` Closing Time '' , the latter being purely
instrumental . The songs on Closing Time are often noted for their lyrical content and vary in form .
</item 1>

<item 2>
Sing (2016 American film)
The animation was created entirely in France by Illumination MacGuff . Soundtrack ( edit ) Main article : Sing : Original Motion Picture Soundtrack A soundtrack
album for the film was released on December 21 , 2016 . Release ( edit ) The almost complete film was screened as a work in progress beginning September 11 ,
2016 at the Toronto International Film Festival . Universal Studios released the film on December 21 , 2016 . Home Media ( edit ) Sing was released on Blu - ray
, Blu - ray 3D , Ultra HD Blu - ray and DVD on March 21 , 2017 . It includes three short films : Gunter Babysits , Love at First Sight , and Eddie 's Life Coach
. In Gunter Babysits , Gunter offers to watch over Rosita and Norman 's piglets while they are away as he works to prove himself to be a good babysitter . In
Love at First Sight , Johnny sets Miss Crawly up with an online dating website where she manages to score a date with a lizard named Herman .
</item 2>

<item 3>
Stranger Things
Jump up ^ Galbraith , Alex ( June 8 , 2017 ) . `` The ' Stranger Things ' Soundtrack Is Coming Out On A Cassette That Looks Like A Old VHS '' . Uproxx .
Retrieved June 9 , 2017 . Jump up ^ Holub , Christian ( December 6 , 2016 ) . `` Stranger Things soundtracks score Grammy nods '' . Entertainment Weekly .
Retrieved December 11 , 2016 . Jump up ^ Cantrell , Liza ( October 12 , 2017 ) . `` Listen to a New Song From the Stranger Things Season 2 Soundtrack '' . Spin
. Retrieved October 12 , 2017 . Jump up ^ Leight , Elisa ( October 12 , 2017 ) . `` ' Stranger Things ' Previews Season Two Soundtrack With Majestic New Song ''
. Rolling Stone . Retrieved October 12 , 2017 . Jump up ^ de Moraes , Lisa ( January 17 , 2016 ) .
</item 3>

<item 4>
Freaky Friday (song)
production Twice as Nice -- composition , production Serban Ghenea -- mix engineering Patrizio Pigliarono -- engeineering Charts ( edit ) Chart ( 2018 ) Peak
position Australia ( ARIA ) Austria ( Ö3 Austria Top 40 ) 20 Belgium ( Ultratop 50 Flanders ) 46 Belgium ( Ultratip Wallonia ) Canada ( Canadian Hot 100 ) 10
Denmark ( Tracklisten ) 13 France ( SNEP ) 113 Germany ( Official German Charts ) 21 Greece ( IFPI Greece ) 16 Hungary ( Stream Top 40 ) 24 Ireland ( IRMA )
Netherlands ( Single Top 100 ) 28 New Zealand ( Recorded Music NZ ) Norway ( VG - lista ) 22 Portugal ( AFP ) 28 Scotland ( Official Charts Company ) Sweden (
Sverigetopplistan ) 21 Switzerland ( Schweizer Hitparade ) 33 UK Singles ( Official Charts Company ) US Billboard Hot 100 8 US Hot R&B / Hip - Hop Songs (
Billboard ) 5 US Rhythmic ( Billboard ) 16 Certifications ( edit ) Region Certification Certified units / Sales Australia ( ARIA ) Gold 35,
</item 4>

<item 5>
Closing Time (album)
Critical reaction to Closing Time was positive . The album 's only single , `` Ol ' ' 55 '' , attracted attention due to a cover version by Waits 's more
popular label mates , the Eagles . Other songs from the album were covered by Tim Buckley and Bette Midler . The album was certified Gold in the UK and has
gained a contemporary cult following among rock fans . Since its release , the album has been reissued on LP in 1976 , on CD in 1992 and 1999 , and 180 gram LP
in 2010 . Contents ( hide ) 1 Background 2 Recording 3 Composition 4 Packaging 5 Release 6 Reception 7 Influence 8 Track listing 9 Personnel 9.1 Musicians 9.2
Guest musicians 9.3 Technical personnel 10 Chart positions 11 Certifications 11.1 References 11.2 Bibliography Background ( edit ) The Troubadour was the site
of many early Waits performances Tom Waits began his musical career in 1970 , performing every Monday night at The Troubadour , a venue in Los Angeles ,
California .
</item 5>

<item 6>
For What It's Worth
( Part 2 ) : UNT Digital Library '' ( audio ) . Pop Chronicles . University of North Texas Libraries . ^ Jump up to : `` Sunset Strip Riots Closing of club
ignited the ' Sunset Strip riots ' '' . Los Angeles Times . 2007 - 08 - 05 . Retrieved 2012 - 01 - 16 . Jump up ^ Einarson , John ; Furay , Richie ( 2004 ) .
For What It 's Worth : The Story of Buffalo Springfield . Taylor Trade Publications . p. 127 . ISBN 978 - 0 - 8154 - 1281 - 6 . Jump up ^ Jimmy McDonough ( 2003
) . Shakey : Neil Young 's Biography . Random House . p. 201 . Jump up ^ `` Top 20 Pop Spotlight Cher - For What It 's Worth '' . Billboard . Nielsen Business
Media , Inc. 16 Aug 1969 . Jump up ^ Lustig , Jay ( 18 February 2011 ) .
</item 6>

<item 7>
Graph query row:
entity: Buffalo Springfield
relationship: PART_OF
related: For What It's Worth
</item 7>

<item 8>
For What It's Worth
Released January 1967 Format 7 - inch single Recorded December 5 , 1966 Studio Columbia Studios , Hollywood Genre Folk rock country rock psychedelic rock Length
2 : 37 Label Atco Songwriter ( s ) Stephen Stills Producer ( s ) Charles Greene Brian Stone Buffalo Springfield singles chronology `` Burned '' ( 1966 ) `` For
What It 's Worth '' ( 1967 ) `` Bluebird '' ( 1967 ) `` Burned '' ( 1966 ) `` For What It 's Worth '' ( 1967 ) `` Bluebird '' ( 1967 ) `` For What It 's Worth (
Stop , Hey What 's That Sound ) '' ( often referred to as simply `` For What It 's Worth '' ) is a song written by Stephen Stills . It was performed by Buffalo
Springfield , recorded on December 5 , 1966 , and released as a single on Atco Records in January 1967 . The single peaked at number seven on the Billboard Hot
100 chart .
</item 8>

<item 9>
For What It's Worth
Entertainment.time.com . Retrieved 2016 - 09 - 30 . Jump up ^ `` Oui 3 '' . Blair Booth Music . Retrieved 6 April 2016 . Jump up ^ `` Oui 3 '' . Official Charts
. Retrieved 6 April 2016 . Jump up ^ `` EXCLUSIVE ! Haley Reinhart Covering The ' 60s Classic For What It 's Worth Is As Chilling As Our Current Political
Climate ! Listen ! '' . PerezHilton . August 10 , 2017 . Retrieved August 10 , 2017 . External links ( edit ) Reasontorock analysis of song Lyrics of this song
at MetroLyrics Buffalo Springfield Richie Furay Dewey Martin Jim Messina Stephen Stills Neil Young Bruce Palmer Studio albums Buffalo Springfield Buffalo
Springfield Again Last Time Around Compilations and box sets Retrospective : The Best of Buffalo Springfield Buffalo Springfield ( compilation album ) Buffalo
Springfield ( box set ) Songs `` For What It 's Worth '' `` Sit Down , I Think I Love You '' `` Mr.
</item 9>

<item 10>
Closing Time (album)
The songs on Closing Time are often noted for their lyrical content and vary in form . `` Ol ' ' 55 '' narrates the story of a man riding `` lickety splitly ''
in a car and is often seen as a song about escapism , `` like his near - contemporary Bruce Springsteen . '' This theme is also present in `` Old Shoes '' which
narrates another story about `` a footloose young stud hitting the road and semi-sneering '' , particularly in lyrics such as `` your tears can not bind me
anymore '' and `` my heart was not born to be tamed . '' Other lyrics on the album are described as melancholic , particularly `` Lonely '' , `` I Hope That I
Do n't Fall in Love with You '' and `` Grapefruit Moon '' , which are `` both self - conscious and lacklustre . '' The intro to `` Midnight Lullaby '' borrows
lyrics from the English nursery rhyme `` Sing a Song of Sixpence '' . This form of song - writing became a lifelong habit of Waits following the writing of ``
Midnight Lullaby '' , in which he `` assembled lyrics from fragments of oral tradition . ''
</item 10>

<item 11>
For What It's Worth
`` What is Country Rock ? '' . ThoughtCo . About.com . Retrieved March 12 , 2017 . Jump up ^ Jim DeRogatis ( 1996 ) . Kaleidoscope Eyes : Psychedelic Rock from
the ' 60s to the ' 90s . Carol Publishing Group . p. 51 . ISBN 978 - 0 - 8065 - 1788 - 9 . Retrieved 13 October 2015 . Jump up ^ Google Books archive Billboard
March 25 , 1967 retrieved 25 March 2017 Jump up ^ `` Acclaimed Music Top 3000 songs '' . Acclaimed Music . 27 May 2009 . ^ Jump up to : David Browne ( November
11 , 2016 ) . `` ' For What It 's Worth ' : Inside Buffalo Springfield 's Classic Protest Song '' . Rolling Stone . Jump up ^ Gilliland , John ( 1969 ) . ``
Show 34 -- Revolt of the Fat Angel : American musicians respond to the British invaders .
</item 11>

<item 12>
Sing (2016 American film)
Despite an interruption by Judith , Ash sings her original rock song `` Set It All Free . '' Mike returns to the show and sings Frank Sinatra 's `` My Way . ''
Meena finally overcomes her fears and sings Stevie Wonder 's `` Do n't You Worry ' bout a Thing , '' which literally brings down the house . The show becomes a
success and impresses Nana , who was in the audience . Nana buys the lot and the theater is rebuilt and reopened . Voice cast ( edit ) Matthew McConaughey ,
Reese Witherspoon , Scarlett Johansson , Tori Kelly , Taron Egerton , and Nick Kroll at the film 's premiere at the Toronto International Film Festival .
Matthew McConaughey as Buster Moon , an optimistic koala who plans to save his theater from closure by holding a singing competition . Reese Witherspoon as
Rosita , a pig who gave up her teenage music dreams to become a devoted wife to Norman , and mother to their 25 piglets . Seth MacFarlane as Mike , an arrogant
street musician mouse with a big Frank Sinatra-esque voice .
</item 12>

<item 13>
Closing Time (album)
`` Closing Time '' ( instrumental ) 4 : 20 Total length : 45 : 46 Personnel ( edit ) Musicians ( edit ) Tom Waits -- vocals , piano , guitar , harmonium ,
harpsichord , celeste Delbert Bennett -- trumpet Shep Cooke -- guitar , backing vocals on `` Old Shoes ( & Picture Postcards ) '' Peter Klimes -- guitar , pedal
steel guitar on `` Rosie '' Bill Plummer -- double bass John Seiter -- drums ; backing vocals on `` Ol ' 55 '' and `` Rosie '' Guest musicians ( edit ) Arni
Egilsson -- bass guitar on `` Closing Time '' ( Instrumental ) Jesse Ehrlich -- cello on `` Martha '' Tony Terran -- trumpet on `` Closing Time '' (
Instrumental ) Technical personnel ( edit ) Ed Caraeff -- photography Richie Moore -- additional engineering Cal Schenkel -- design , artwork Jerry Yester --
production , engineering Chart positions ( edit ) Chart ( 2000 ) Peak position Irish Albums Chart 29 Certifications ( edit ) Region Certification Certified
units / Sales United Kingdom ( BPI ) Gold 100,000 Summaries shipments figures based on certification alone References ( edit ) Jump up ^ `` Releases '' .
</item 13>

<item 14>
Closing Time (album)
The album received little coverage the United Kingdom and elsewhere internationally , with its promotion being little more than a featured advert in the NME .
Closing Time did not chart upon its release although in 2000 , the album peaked at number 28 in the Irish Albums Chart . The album was certified Silver in the
United Kingdom in 2004 with shipments of over 60,000 copies and was later certified Gold in 2012 with shipments of over 100,000 copies . Influence ( edit ) Tim
Buckley was one of the first artists to be influenced by Waits , covering `` Martha '' the same year it was released Closing Time reached a wider audience
through cover versions of its songs by more successful artists and have since continued to have been covered . Later in 1973 , Tim Buckley released the album
Sefronia , with a cover of `` Martha , '' the first ever cover of a Waits song by a known artist . Buckley 's version was also included in the 1995 tribute
compilation Step Right Up : The Songs of Tom Waits .
</item 14>

<item 15>
Closing Time (album)
Jump up ^ `` Tom Waits : Album Guide '' . Rolling Stone . Archived from the original on September 19 , 2011 . Retrieved November 25 , 2015 . Jump up ^ Holden ,
Stephen ( April 26 , 1973 ) . `` Closing Time by Tom Waits Music Reviews '' . Rolling Stone . Retrieved April 23 , 2011 . ^ Jump up to : `` Discography Tom
Waits '' . irish-charts.com . Hung Medien . Retrieved July 26 , 2012 . Jump up ^ Welcome to the Neighborhood -- Meat Loaf at AllMusic . Retrieved July 26 , 2012
. Jump up ^ On the Border -- Eagles at AllMusic . Retrieved July 26 , 2012 . Jump up ^ Pursuit of Happiness -- Beat Farmers at AllMusic . Retrieved July 26 ,
2012 . Jump up ^ Black Music for White People -- Screamin ' Jay Hawkins at AllMusic . Retrieved July 26 , 2012 .
</item 15>

<item 16>
Stranger Things
The show 's theme is based on an unused work Stein composed much earlier that ended up in the library of work they shared with the production staff , who
thought that with some reworking would be good for the opening credits . In addition to original music , Stranger Things features period music from artists
including The Clash , Joy Division , Toto , New Order , The Bangles , Foreigner , Echo and the Bunnymen , Peter Gabriel , and Corey Hart , as well as excerpts
from Tangerine Dream , John Carpenter , and Vangelis . In particular , The Clash 's `` Should I Stay or Should I Go '' was specifically picked to play at
pivotal moments of the story , such as when Will is trying to communicate with Joyce from the Upside Down . Soundtracks Stranger Things ' original soundtrack ,
consisting of 75 songs from Stein and Dixon split across two volumes , was released by Lakeshore Records . Digital release and streaming options were released
on August 10 and 19 , 2016 for the two volumes , respectively , while retail versions were available on September 16 and 23 , 2016 .
</item 16>

<item 17>
Let My Love Open the Door
Songfacts.com . Jump up ^ `` Pete Townshend UK charts '' . Official Charts . Jump up ^ `` Pete Townshend US charts '' . Billboard . Jump up ^ Joel Whitburn 's
Top Pop Singles 1955 - 1990 - ISBN 0 - 89820 - 089 - X Jump up ^ Collectionscanada.gc.ca Archived 2016 - 04 - 25 at the Wayback Machine . Jump up ^
Musicoutfitters.com Jump up ^ `` The Covers EP : Various artists : MP3 Downloads '' . Amazon.com . Retrieved 2016 - 10 - 16 . Jump up ^ `` Help us open the door
to better cancer care # LetMyLoveOpenTheDoor '' . Firstcitizens.com . Retrieved 2016 - 10 - 16 . Jump up ^ `` Walmart TV Commercial , ' Christmas Like a Rock
Star ' Song by Pete Townshend '' . Ispot.tv . Retrieved December 6 , 2017 . Jump up ^ `` Leathal Weapon ( TV series ) `` Fools Rush '' Soundtracks ( 2017 ) `` .
</item 17>

<item 18>
Stranger Things
NME . Retrieved September 5 , 2016 . Jump up ^ Mylnar , Phillip ( July 25 , 2016 ) . `` Unpacking the ' 80s nostalgia of the ' Stranger Things ' soundtrack '' .
Mashable . Retrieved February 10 , 2017 . ^ Jump up to : Minsker , Evan ( August 10 , 2016 ) . `` Netflix 's Stranger Things Soundtrack Detailed '' . Pitchfork
. Retrieved August 19 , 2016 . Jump up ^ Yoo , Noah ( August 16 , 2016 ) . `` Inside the Spellbinding Sound of `` Stranger Things '' `` . Pitchfork . Retrieved
February 10 , 2017 . Jump up ^ Sodomsky , Sam ( March 24 , 2017 ) . `` '' Stranger Things '' Soundtracks Get Cool Vinyl Releases , Box Set `` . Pitchfork .
Retrieved March 26 , 2017 . Jump up ^ Galbraith , Alex ( June 8 , 2017 ) .
</item 18>

<item 19>
For What It's Worth
Against the background of these civil disturbances , Stills recorded the song on December 5 , 1966 . Production ( edit ) Stills said in an interview that the
name of the song came about when he presented it to the record company executive Ahmet Ertegun who signed Buffalo Springfield to the Atlantic Records - owned
ATCO label . He said : `` I have this song here , for what it 's worth , if you want it . '' Another producer , Charlie Greene , claims that Stills first said
the above sentence to him , but credits Ahmet Ertegun with subtitling the single `` Stop , Hey What 's That Sound '' so that the song would be more easily
recognized . The song was recorded on December 5 , 1966 at Columbia Studios , Hollywood . Tom Dowd claims he mixed the song at Atlantic 's studio in New York ,
though this is disputed by others . He did take part in the production of Cher 's version of the song in 1969. . The song is distinguished with the use of the
guitar harmonics technique and sound . Legacy ( edit ) The song quickly became a well - known protest song .
</item 19>

<item 20>
For What It's Worth
For What It 's Worth - wikipedia For What It 's Worth Jump to : navigation , search This article is about the Stephen Stills song . For other uses , see For
What It 's Worth ( disambiguation ) . `` What 's that sound ? '' redirects here . For the album , see What 's That Sound ? `` For What It 's Worth '' Single by
Buffalo Springfield from the album Buffalo Springfield B - side `` Do I Have to Come Right Out and Say It ? ''
</item 20>
=== END ITEM id=6c364dabbd16ab42 ===

=== ITEM id=1c9c098ec474ab77 ===
Gold sentences and facts:
Sentence 0: of Montreal is an American experimental pop band from Athens, Georgia.
  Fact 0.0: of Montreal is an American band.
  Fact 0.1: of Montreal is an experimental pop band.
  Fact 0.2: of Montreal is from Athens, Georgia.
Sentence 1: Vib Gyor was a band that was formed in Leeds, England.
  Fact 1.0: Vib Gyor was a band.
  Fact 1.1: Vib Gyor was formed in Leeds, England.

Retrieved items:
<item 1>
OK Go
OK Go is an American rock band originally from Chicago, Illinois, now based in Los Angeles, California.

 The band is composed of Damian Kulash (lead vocals, guitar), Tim Nordwind (bass guitar and vocals), Dan Konopka (drums and percussion) and Andy Ross (guitar,
keyboards and vocals), who joined them in 2005, replacing Andy Duncan.

 The band is known for its often quirky and elaborate one-take music videos.
</item 1>

<item 2>
This Mortal Coil
This Mortal Coil was a music collective led by Ivo Watts-Russell, founder of the British record label 4AD.

 Although Watts-Russell and John Fryer were technically the only two official members, the band's recorded output featured a large rotating cast of supporting
artists, many of whom were otherwise associated with 4AD, including members of Cocteau Twins, Colourbox, and Dead Can Dance.

 The project became known for its gothic, dream pop sound, and released three full albums beginning in 1984 with "It'll End in Tears".
</item 2>

<item 3>
Clearview 77
Clearview 77 was a punk rock quartet hailing from Brooklyn, NY.

 Born in the summer of 1996, CV77 was the true definition of the "local" band.

 The band has played countless shows within the East Coast with acts like Face to Face, New Found Glory, Finch, Saves the Day, The Amazing Crowns, US Bombs, Big
Wig, Murphy's Law, Alkaline Trio, The Queers, GOB, and many more.

 In their 8-year existence the band managed to finish at the top of the charts and competitions for CMJ, Discmakers, Garageband.com, mp3.com, Jim Beam,
Loudenergy, had a song aired on CNN and Good Morning America, and added to college radio stations across the US.

 The band also finished in the top 10 in 92.3 FM K-ROCK' best unsigned band of 2000 contest.

 Clearview 77 have also been featured on multiple compilations with acts like NOFX, New Found Glory, Auto Pilot Off, Agnostic Front, Midtown, ALL, Saves the
Day, Down By Law, Circle Jerks, and many more.
</item 3>

<item 4>
Montreal Victorias
The Victoria Hockey Club of Montreal, Quebec, Canada was an early men's amateur ice hockey club.

 Its date of origin is ascribed to either 1874, 1877 or 1881, making it either the first or second organized ice hockey club after McGill University.

 The club played at its own rink, the Victoria Skating Rink in Montreal.

 The club was winners of the Stanley Cup in 1895 and held it except for a period in 1896 until 1899.

 The club remained amateur, splitting from the ranks of teams turned professional in 1908.

 The amateur hockey club was the first winner of the Allan Cup and continued in play until 1939 after its 65th season.

 The club often also fielded junior and intermediate teams.
</item 4>

<item 5>
Mike Oldfield
Michael Gordon Oldfield (born 15 May 1953) is an English musician and composer.

 His work blends progressive rock with world, folk, classical, electronic, ambient, and new-age music.

 His biggest commercial success is the 1973 album "Tubular Bells"which launched Virgin Records and became a hit in America after its opening was used as the
theme for the film "The Exorcist".

 He recorded the 1983 hit single "Moonlight Shadow" and a rendition of the Christmas piece "In Dulci Jubilo".
</item 5>

<item 6>
Glassjaw
Glassjaw is an American post-hardcore band from Long Island, New York.

 The band is fronted by vocalist Daryl Palumbo and guitarist Justin Beck.

 The band has been influential in the progression of the underground music scene in the eastern United States and United Kingdom and on the post-hardcore genre,
and are known for their intense live shows and frequent line-up changes.
</item 6>

<item 7>
Bullmoose
Bullmoose (aka Zach Dobbins) is a Canadian rock band formed in Elgin, Ontario in 1996.

 Three of the original members continue in the band, which today is based in Montreal.

 They include twin brothers Jeff Cowan (drums/vocals) and Seamus Cowan (bass/vocals) from Westport, Ontario and Eric Lawrance (guitar/vocals) from Delta,
Ontario, who launched the band when they attended school at Montreal.

 The band performs in the rock music genre, citing experimental influences of the late 1960s and early 1970s.
</item 7>

<item 8>
Morbo (band)
Morbo was a Mexican electronica/synthpop/ambient/alternative rock group formed by Juan Carlos Lozano.

 Lozano was one of the four founding members of Moenia, which originally included Juan Carlos Lozano as lead vocalist on 1997's debut album 'Moenia' and its
1998 companion remix album 'Moenia Mixes'.

 Despite the acclaimed success of 1997's Moenia and 1998's remix album, in itself a risky and previously-unheard of novelty in the Mexican music industry, and
due to disagreements between Lozano, Jorge Soto and Alejandro 'Midi' Ortega as to the creative route Moenia should take, Lozano decided to leave Moenia as
vocalist with original founding member Alfonso Pichardo returning as lead singer.

 Lozano then formed the perhaps less commercial, still synth-oriented, but more guitar-centered Morbo, whose musical vision first came to fruition in 2001's
eponymous "Morbo".
</item 8>

<item 9>
Electric Guitars
Electric Guitars were an English band formed early in 1980 by Neil Davenport (vocals, lyrics) and Richard Hall (bass, vocals) who were both studying English at
Bristol University.

 The band soon increased to a five-man line-up, with Andy Saunders (guitar, vocals), Matt Salt (drums) and Dick Truscott (keyboards), they also later added two
backing singers: Sara and Wendy Patridge.

 Their first single "Health" / "Continental Shelf" was released on local label Fried Egg Records in 1980.
</item 9>

<item 10>
The Famines (band)
The Famines are a Canadian indie rock band formed in 2008 in Edmonton, Alberta, Canada now based in Montreal, Quebec, Canada.

 The two piece band uses a modern and minimalistic approach that draws comparison to mid 1970's protopunk and fuzzy garage rock.

The band name is meant to be a commentary on the continued feeling of emptiness and lacking in a society that is materially fulfilled.

 The band has two members, R. E. Biesinger on guitar and vocals, and Drew Demers on the drums.
</item 10>

<item 11>
The White EP (Vib Gyor EP)
The "White EP" is a promo EP from the Leeds band Vib Gyor.

 It was first sold on their UK tour with American band Transfer and was released through their My Space page and official web-site on 13 November 2007.

 It is the follow-up to their The Secret EP.

 It was recorded in Rockfield studios in South Wales and produced by Ken Thomas.
</item 11>

<item 12>
Onyx (Cornish band)
The Onyx or Onyx is a psychedelic rock band formed in Wadebridge, Cornwall, UK in 1965.

 Out of the ashes of Rick & The Hayseeds the band came to be known as The Onyx Set, named after an Onyx ring owned by original band member Mike Black-Borow.

 After various changes in the line-up they shortened their name to The Onyx and the classic line-up was formed.

 The band members were: guitarist Alan Hodge, who had previously played with various local bands such as The Buccaneers and The Fabulous Jaguars, vocalist Tony
Priest, bassist Dick Bland, keyboard player Steve Cotton and drummer Roger Dell.
</item 12>

<item 13>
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
</item 13>

<item 14>
Fallen (Vib Gyor song)
"Fallen" was the first single from the Leeds band Vib Gyor.

 It was first given limited release in July 2006, and has attained critical acclaim and a large amount of radio play on both sides of the atlantic.
</item 14>

<item 15>
Vib Gyor
Vib Gyor was a band that was formed in Leeds, England.

 The name was derived from the first letters of all the colours in the rainbow, in order from the shortest to longest wavelengths.
</item 15>

<item 16>
The Gorgeous
The Gorgeous were a Canadian metalcore band formed in the summer of 2003 in Montreal.

 The band formed with Dali Shaw on guitar, Julien Brousseau on Bass and Miguel Shaw on drums.

 The three played a few shows without a vocalist and quickly recruited Jordon Daniel.
</item 16>

<item 17>
Of Montreal
of Montreal is an American experimental pop band from Athens, Georgia.

 It was founded by frontman Kevin Barnes in 1996, named after a failed romance between Barnes and a woman "of Montreal."

 The band is identified as part of the Elephant 6 collective.

 Throughout its existence, of Montreal's musical style has evolved considerably and drawn inspiration from numerous 1960s psychedelic pop acts.
</item 17>

<item 18>
Graph query row:
band: Vib Gyor
formation_location_relationship: LOCATED_IN
formation_place: Leeds
location_relationship: LOCATED_IN
location: England
</item 18>

<item 19>
Bloc Party
Bloc Party are an English indie rock band, currently composed of Kele Okereke (lead vocals, rhythm guitar, keyboards, sampler), Russell Lissack (lead guitar,
keyboards), Justin Harris (bass guitar, keyboards, saxophones, backing vocals) and Louise Bartle (drums, percussion).

 Former members Matt Tong and Gordon Moakes left the band in 2013 and 2015 respectively.

 Their brand of music, whilst rooted in rock, retains elements of other genres such as electronica and house music.

 The band was formed at the 1999 Reading Festival by Okereke and Lissack.

 They went through a variety of names before settling on Bloc Party in 2003.

 Moakes joined the band after answering an advert in "NME" magazine, while Tong was picked via an audition.

 Bloc Party got their break by giving BBC Radio 1 DJ Steve Lamacq and Franz Ferdinand's lead singer, Alex Kapranos, a copy of their demo "She's Hearing Voices".
</item 19>

<item 20>
The Secret (Vib Gyor EP)
The Secret EP is the EP from the Leeds band Vib Gyor.

 It was released on 5 March 2007, and is the follow-up to their well-received debut single, "Fallen".

 It was recorded in Bath and produced by Paul Corkett.

 It also has a hidden fifth instrumental track - which the band recently revealed was called <:.

~.

:>
</item 20>
=== END ITEM id=1c9c098ec474ab77 ===

=== ITEM id=f4a6f9fc5f74ea20 ===
Gold sentences and facts:
Sentence 0: The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of the Mahanadi Delta .
  Fact 0.0: The Eastern Coastal Plains refers to a wide stretch of landmass of India.
  Fact 0.1: The Eastern Coastal Plains lie between the Eastern Ghats and the Bay of Bengal.
  Fact 0.2: The Eastern Coastal Plains are wider and more leveled than the western coastal plains.
  Fact 0.3: The Eastern Coastal Plains stretch from Tamil Nadu in the south to West Bengal in the north.
  Fact 0.4: The Eastern Coastal Plains stretch through Andhra Pradesh and Odisha.
  Fact 0.5: Chilka Lake is a brackish water lake along the eastern coastal plain.
  Fact 0.6: Chilka Lake lies in the state of Odisha.
  Fact 0.7: Chilka Lake stretches to the south of the Mahanadi Delta.
Sentence 1: It is locally known as Utkal Plains in the Northern part between Cossye and Rushikulya Rivers , Northern Circars in the Central part between Rushikulya and Krishna Rivers and , as Coromandel Coast in the Southern part from the south of river Krishna till the Southern tip of Mainland India at Cape Comorin where it merges with the Western Coastal Plains .
  Fact 1.0: The Eastern Coastal Plains are locally known as Utkal Plains in the northern part between the Cossye and Rushikulya Rivers.
  Fact 1.1: The Eastern Coastal Plains are known as Northern Circars in the central part between the Rushikulya and Krishna Rivers.
  Fact 1.2: The Eastern Coastal Plains are known as Coromandel Coast in the southern part from the south of the river Krishna to the southern tip of mainland India at Cape Comorin.
  Fact 1.3: The Coromandel Coast merges with the Western Coastal Plains at Cape Comorin.

Retrieved items:
<item 1>
Economy of India
India receives an average annual rainfall of 1,208 millimetres ( 47.6 in ) and a total annual precipitation of 4000 billion cubic metres , with the total
utilisable water resources , including surface and groundwater , amounting to 1123 billion cubic metres . 546,820 square kilometres ( 211,130 sq mi ) of the
land area , or about 39 % of the total cultivated area , is irrigated . India 's inland water resources and marine resources provide employment to nearly six
million people in the fisheries sector . In 2010 , India had the world 's sixth - largest fishing industry . Amul Dairy Plant at Anand was a highly successful
co-operative started during the green revolution in the 1960s India exports more than 100,000 tonnes of processed cashew kernels every year . There are more
than 600 cashew processing units in Kollam alone . India is the largest producer of milk , jute and pulses , and has the world 's second - largest cattle
population with 170 million animals in 2011 .
</item 1>

<item 2>
Eastern coastal plains
pp. 20 -- 21 . ISBN 8171725163 . Geography of India Climate Climate Climatic regions Geology Fossil Parks Geology of India Indian Plate Stones Landforms Beaches
Canals Desert Extreme points Glaciers Islands Lakes Mountains Rivers Valleys Volcanoes Waterfalls Plains Indo - Gangetic Eastern Coastal Western Coastal Regions
North India Northeast India East India South India West India Central India Subdivisions Autonomous administrative divisions States and territories Districts
Cities Towns Municipalities Environment Biogeographic classification Ecoregions Fauna Flora Forests Issues Protected Areas Wildlife This Indian location article
is a stub . You can help Wikipedia by expanding it . Retrieved from `` https://en.wikipedia.org/w/index.php?title=Eastern_coastal_plains&oldid=812520937 ''
Categories : Plains of India Coasts of India India geography stubs Hidden categories : Articles needing additional references from May 2015 All articles needing
additional references India articles missing geocoordinate data All articles needing coordinates All stub articles Talk About Wikipedia हिन्दी Português தமிழ்
Edit links This page was last edited on 28 November 2017 , at 08 : 32 .
</item 2>

<item 3>
Eastern coastal plains
Eastern coastal plains - Wikipedia Eastern coastal plains Jump to : navigation , search This article relies largely or entirely on a single source . Relevant
discussion may be found on the talk page . Please help improve this article by introducing citations to additional sources . ( May 2015 ) View of Fields at
Biccavolu , Eastern coastal plains , Andhra Pradesh The Eastern Coastal Plains refers to a wide stretch of landmass of India , lying between the Eastern Ghats
and the Bay of Bengal . It is wider and leveled than the western coastal plains and stretches from Tamil Nadu in the south to West Bengal in the north through
Andhra Pradesh and Odisha . Chilka Lake is a brackish water lake along the eastern coastal plain . It lies in the state of Odisha and stretches to the south of
the Mahanadi Delta . Deltas of many of India 's rivers form a major portion of these plains . The Mahanadi , Godavari , Kaveri and Krishna rivers drain these
plains . The region receives both the Northeast & Southwest monsoon rains with its annual rainfall averaging between 1,000 and 3,000 mm ( 39 and 118 in ) .
</item 3>

<item 4>
Dead Sea
Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu
Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley
Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic
plains moist deciduous forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau
Coromandel Coast Konkan False Divi Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay
of Bengal Gulf of Khambhat Gulf of Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman
Islands Nicobar Islands Maldive Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater
</item 4>

<item 5>
Eastern coastal plains
The width of the plains varies between 100 and 130 km ( 62 to 80 miles ) . It is locally known as Utkal Plains in the Northern part between Cossye and
Rushikulya Rivers , Northern Circars in the Central part between Rushikulya and Krishna Rivers and , as Coromandel Coast in the Southern part from the south of
river Krishna till the Southern tip of Mainland India at Cape Comorin where it merges with the Western Coastal Plains . See also ( edit ) Western Coastal Plains
References ( edit ) Jump up ^ Sr. Bimcy ; Sr. Sisily ; Charlotte . Bibliographic information . Scholar Publishing House . pp. 20 -- 21 . ISBN 8171725163 .
</item 5>

<item 6>
Sub-Saharan Africa
Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous forests
Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False Divi
Point Hindi Belt Ladakh Aksai Chin Gilgit - Baltistan Baltistan Shigar Valley Karakoram Saltoro Mountains Siachen Glacier Bay of Bengal Gulf of Khambhat Gulf of
Kutch Gulf of Mannar Trans - Karakoram Tract Wakhan Corridor Wakhjir Pass Lakshadweep Andaman and Nicobar Islands Andaman Islands Nicobar Islands Maldive
Islands Alpide belt Southeast Mainland Indochina Malay Peninsula Maritime Peninsular Malaysia Sunda Islands Greater Sunda Islands Lesser Sunda Islands
Indonesian Archipelago Timor New Guinea Bonis Peninsula Papuan Peninsula Huon Peninsula Huon Gulf Bird 's Head Peninsula Gazelle Peninsula Philippine
Archipelago Luzon Visayas Mindanao Leyte Gulf Gulf of Thailand East Indies Nanyang Alpide belt Asia - Pacific Tropical Asia Ring of Fire Regions of Europe North
Nordic Northwestern Scandinavia Scandinavian Peninsula
</item 6>

<item 7>
Geography of Nigeria
Plains rise to the north of the valleys . To the southwest of the Niger there is `` rugged '' highland , and to the southeast of the Benue hills and mountains
are found all the way to the border with Cameroon . Coastal plains are found in both the southwest and the southeast . Niger Delta ( edit ) This section needs
expansion . You can help by adding to it . ( January 2011 ) The Niger Delta is located in the southern part of Nigeria . It is one of the world 's largest
arcuate fan - shaped river deltas . The riverine area of the Niger Delta is a coastal belt of swamps bordering the Atlantic ocean . The swamps are vegetated
tidal flats formed by a reticulate pattern of interconnected meandering creeks and distributaries of the River Niger . Vegetation of the Niger Delta ( edit )
The vegetation of the Niger Delta consist mainly of forest swamps . The forest are of two types , nearest the sea is a belt of saline / brackish Mangrove swamp
separated from the sea by sand beach ridges within the mangrove swamp . Numerous sandy islands occur with fresh water vegetation .
</item 7>

<item 8>
Ring of Fire
Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant Southern Levant Transjordan Jordan Rift Valley Levantine Sea Golan Heights Hula Valley
Gaza Strip West Bank Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria
Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland
Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats
Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus
Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal Plains Meghalaya subtropical forests MENASA Lower Gangetic plains moist deciduous
forests Northwestern Himalayan alpine shrub and meadows Doab Bagar tract Great Rann of Kutch Little Rann of Kutch Deccan Plateau Coromandel Coast Konkan False
Divi Point Hindi Belt Ladakh Aksai Chin
</item 8>

<item 9>
Sub-Saharan Africa
Arabian Peninsula Najd Hejaz Tihamah Eastern Arabia South Arabia Hadhramaut Arabian Peninsula coastal fog desert Tigris -- Euphrates Mesopotamia Upper
Mesopotamia Lower Mesopotamia Sawad Nineveh plains Akkad ( region ) Babylonia Canaan Aram Eber - Nari Suhum Eastern Mediterranean Mashriq Kurdistan Levant
Southern Levant Transjordan Jordan Rift Valley Israel Levantine Sea Golan Heights Hula Valley Galilee Gilead Judea Samaria Arabah Anti-Lebanon Mountains Sinai
Peninsula Arabian Desert Syrian Desert Fertile Crescent Azerbaijan Syria Palestine Iranian Plateau Armenian Highlands Caucasus Caucasus Mountains Greater
Caucasus Lesser Caucasus North Caucasus South Caucasus Kur - Araz Lowland Lankaran Lowland Alborz Absheron Peninsula Anatolia Cilicia Cappadocia Alpide belt
South Greater India Indian subcontinent Himalayas Hindu Kush Western Ghats Eastern Ghats Ganges Basin Ganges Delta Pashtunistan Punjab Balochistan Kashmir
Kashmir Valley Pir Panjal Range Thar Desert Indus Valley Indus River Delta Indus Valley Desert Indo - Gangetic Plain Eastern coastal plains Western Coastal
Plains Meghalaya subtropical forests MENASA Lower
</item 9>

<item 10>
Eastern coastal plains
Text is available under the Creative Commons Attribution - ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use
and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 10>
=== END ITEM id=f4a6f9fc5f74ea20 ===

=== ITEM id=67fe7c831eac6142 ===
Gold sentences and facts:
Sentence 0:  The album features a pair of duets with Waylon Jennings, one of which was the "There Ain't No Good Chain Gang" single; it was one of Cash's first collaborations with Jennings, and the two recorded songs together throughout the 1980s, including a separate album entitled "Heroes".
  Fact 0.0: The album features a pair of duets with Waylon Jennings.
  Fact 0.1: One of the duets with Waylon Jennings was the "There Ain't No Good Chain Gang" single.
  Fact 0.2: The duet "There Ain't No Good Chain Gang" was one of Johnny Cash's first collaborations with Waylon Jennings.
  Fact 0.3: Johnny Cash and Waylon Jennings recorded songs together throughout the 1980s.
  Fact 0.4: Johnny Cash and Waylon Jennings recorded a separate album entitled "Heroes".
Sentence 1:  Cash and Jennings would also work together as The Highwaymen with Willie Nelson and Kris Kristofferson.
  Fact 1.0: Johnny Cash and Waylon Jennings would also work together as The Highwaymen.
  Fact 1.1: The Highwaymen included Willie Nelson.
  Fact 1.2: The Highwaymen included Kris Kristofferson.
Sentence 2: The Highwaymen was a country music supergroup composed of four of the genre's biggest artists well known for their pioneering influence on the outlaw country subgenre: Johnny Cash, Waylon Jennings, Willie Nelson, and Kris Kristofferson.
  Fact 2.0: The Highwaymen was a country music supergroup.
  Fact 2.1: The Highwaymen was composed of four of the country music genre's biggest artists.
  Fact 2.2: The four artists were well known for their pioneering influence on the outlaw country subgenre.
  Fact 2.3: The Highwaymen members were Johnny Cash, Waylon Jennings, Willie Nelson, and Kris Kristofferson.
Sentence 3:  Active as a group between 1985 and 1995, these four artists recorded three major label albums as The Highwaymen: two on Columbia Records and one for Liberty Records.
  Fact 3.0: The Highwaymen was active as a group between 1985 and 1995.
  Fact 3.1: The Highwaymen recorded three major label albums.
  Fact 3.2: Two of The Highwaymen's major label albums were on Columbia Records.
  Fact 3.3: One of The Highwaymen's major label albums was for Liberty Records.

Retrieved items:
<item 1>
Lonesome Pine Fiddlers
None of them ever had a music lesson yet excelled on every instrument they touched.

 Natives of the Gilbert Creek region of southern West Virginia, Cousin Ezra, along with brothers Ireland (Lazy Ned) and Curly Ray Cline, were part of the
original Lonesome Pine Fiddlers from about 1938, a group that worked on radio at WHIS Bluefield, West Virginia.

 During World War II, Ned was killed in action.

 When the Pine Fiddlers resumed regular daily broadcasts, Charlie, who played multiple instruments, joined them on a regular basis.

 Charlie returned to the Fiddlers briefly before becoming a member of Bill Monroe's Blue Grass Boys.

 During 1952-1955, Charlie worked off and on with Monroe, recording some 38 songs, all on Decca.

 It has been said that he played every instrument at one time or another in the Monroe group except mandolin.

 Charlie spent most of 1953 back with the Lonesome Pine Fiddlers working at WJR radio in Detroit.

 When Ezra brought the band to Pikeville, Kentucky, in November, Charlie rejoined Bill Monroe.
</item 1>

<item 2>
I Would Like to See You Again
I Would Like to See You Again is the 57th album by American country singer Johnny Cash, released on Columbia Records in 1978.

 The title track peaked at #12 on the singles chart, while "There Ain't No Good Chain Gang" reached #2; the album itself peaked at #23.

 The album features a pair of duets with Waylon Jennings, one of which was the "There Ain't No Good Chain Gang" single; it was one of Cash's first
collaborations with Jennings, and the two recorded songs together throughout the 1980s, including a separate album entitled "Heroes".

 Cash and Jennings would also work together as The Highwaymen with Willie Nelson and Kris Kristofferson.
</item 2>

<item 3>
Buford Abner
James Buford Abner (November 10, 1917 - November 19, 2011) was an American songwriter, musician and singer who worked during the early days of country music,
working in both secular and gospel country music genres.

 With his brother Merle Abner, his uncle Stacy Abner, George Hughes and Billy Carrier, he was a member of the Swanee River Boys.

 He was inducted into the Southern Gospel Music Association Hall of Fame in 2002 and the Atlanta Country Music Hall of Fame as a member of the Swanee River
Boys.
</item 3>

<item 4>
Diamond Rio
Diamond Rio is an American country and Christian country music band.

 The band was founded in 1982 as an attraction for the Opryland USA theme park in Nashville, Tennessee, and was originally known as the Grizzly River Boys, then
the Tennessee River Boys.

 It was founded by Matt Davenport, Danny Gregg, and Ty Herndon, the last of whom became a solo artist in the mid-1990s.

 After undergoing several membership changes in its initial years, the band has consisted of the same six members since 1989: Marty Roe (lead vocals, rhythm
guitar), Gene Johnson (mandolin, guitar, fiddle, tenor vocals), Jimmy Olander (lead guitar, Dobro, banjo), Brian Prout (drums), Dan Truman (keyboards, organ,
synthesizer), and Dana Williams (bass guitar, baritone vocals).
</item 4>

<item 5>
The Highwaymen (country supergroup)
The Highwaymen was a country music supergroup composed of four of the genre's biggest artists well known for their pioneering influence on the outlaw country
subgenre: Johnny Cash, Waylon Jennings, Willie Nelson, and Kris Kristofferson.

 Active as a group between 1985 and 1995, these four artists recorded three major label albums as The Highwaymen: two on Columbia Records and one for Liberty
Records.

 Their Columbia works produced three chart singles, including the number one "Highwayman" in 1985.
</item 5>

<item 6>
Danny Shirley
Danny Shirley (born August 12, 1956) is an American country music singer.

 He is best known as the lead singer of the country rock band Confederate Railroad, a role he has held since its formation in 1987.
</item 6>

<item 7>
Confederate Railroad
Confederate Railroad is an American country rock–Southern rock band founded in 1987 in Marietta, Georgia, by Danny Shirley (lead vocals, rhythm guitar), Michael
Lamb (lead guitar), Mark Dufresne (drums), Chris McDaniel (keyboards), Warren "Gates" Nichols (steel guitar) and Wayne Secrest (bass guitar).

 After serving as a backing band for outlaw country acts David Allan Coe and Johnny Paycheck, the band signed to a recording contract with Atlantic Records,
releasing their self-titled debut album that year.

 In the 1990s, they released four more albums for Atlantic.
</item 7>

<item 8>
The Boys Are Back (The Oak Ridge Boys album)
The Boys Are Back is the thirtieth studio album of country music group The Oak Ridge Boys.

 It was released in 2009 under the Spring Hill Music Group label.

 The album marked the group's return to secular country music after releasing gospel albums since 1992.

 The track "Seven Nation Army," a cover of The White Stripes's 2003 song from their album "Elephant", was released as the album's first single.
</item 8>

<item 9>
Leave Them Boys Alone
"Leave Them Boys Alone" is a song recorded by American country music artist Hank Williams Jr. with Waylon Jennings and Ernest Tubb.

 It was released in May 1983 as the second single from Williams' album "Strong Stuff".

 The song reached number 6 on the "Billboard" Hot Country Singles chart.

 It was written by Williams, Dean Dillon, Gary Stewart and Tanya Tucker.

 The song is notable for its combination of two singers associated with the outlaw movement with a country legend from the honky tonk days and golden age of the
Grand Ole Opry.

 Outlaw singers like Williams and Jennings saw themselves as taking country music back to its raw, honky tonk roots, and recording an up tempo song with Tubb
(who would never have received radio airplay in the late 1970s and early 80's) and reaching #6 was a slap in the face to the proponents of the country pop
sound.

 The lyrics of the song, much like Williams' "Family Tradition" echo the sentiment that the outlaw singers and their current escapades were predated by the hard
living honky tonkers of the 1950s such as Hank Williams, Sr.
</item 9>

<item 10>
Lonesome Pine Fiddlers
The Lonesome Pine Fiddlers (1938- 1966) were an early bluegrass band which included such notable "first generation" bluegrass musicians as Ezra Cline, Bobby
Osborne, Paul Williams, Melvin Goins, Charlie Cline, Curly Ray Cline, Larry Richardson and for a short time Jimmy Martin.

 The group was started by Ezra Cline and Curly Ray Cline and was originally named "Cousin Ezra and the Lonesome Pine Fiddlers".

 The Clines came from a large family consisting of musically talented people.

 Ray and Charlie's father, Charlie, was a talented banjo player and the women in the family, Geraldine and Bobbi, were great singers.

 For reasons unknown, Bobbi and Geraldine never joined the band on the road but often joined in at home, especially when notable Country singers, such as Bill
Monroe, Lester Flatt and Earl Scruggs, and Hank Williams, came visiting.

 None of them ever had a music lesson yet excelled on every instrument they touched.
</item 10>

<item 11>
Nashville Tribute Band
The Nashville Tribute Band is a Mormon music group founded by Jason Deere and Dan Truman, the pianist of the popular country group Diamond Rio.
</item 11>

<item 12>
Back in the High Life Again
"Back in the High Life Again" is a 1986 single written by Steve Winwood and Will Jennings and performed by Winwood.

 The single was included on his album "Back in the High Life" and included backing vocals by James Taylor as well as a prominent mandolin played by Winwood.

 "Back in the High Life Again" was Winwood's second number one on the Adult Contemporary chart.

 The single stayed at number one for three weeks and went to number 13 on the "Billboard" Hot 100.
</item 12>

<item 13>
Leave Them Boys Alone
and Ernest Tubb, prior to the music being fairly taken over by the Nashville Sound in the 1960s.
</item 13>

<item 14>
Lonesome Pine Fiddlers
This most talented family of musicians were the best, surpassed by none.

 Finally, on October 1, 2009, The Lonesome Pine Fiddlers got their due when they were inducted into the International Bluegrass Hall of Fame at the Ryman
Theater (the original home of the Grand Ole Opry).

 Bobby Osborne, Melvin Goins and Paul Williams were there to receive the bands award.

 In the crowd of a sold out theater was the son of Ezra Cline, Scotty Ireland Cline, who recalled being in that same theater as a child sitting on stage and
watching the Fiddlers play.

 (At the time, the Opry had bleachers for family just off stage).

 The final act of the evening at the IBMA Awards was the playing of "Pain in my Heart" by Osborne, Goins and Williams along with a Song from the Dillards, who
were also inducted the same evening.
</item 14>

<item 15>
Come from the Heart
"Come from the Heart" is a country music song written by Richard Leigh and Susanna Clark and published in 1987.

 It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and
released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
</item 15>

<item 16>
There Ain't No Good Chain Gang
"There Ain't No Good Chain Gang" is a song written by Hal Bynum and Dave Kirby, and recorded by American country music artists Johnny Cash and Waylon Jennings.

 It was released in May 1978 as the second single from the album "I Would Like to See You Again".

 The song reached #2 on the "Billboard" Hot Country Singles & Tracks chart.
</item 16>

<item 17>
The Closer You Get...
The Closer You Get... is the seventh studio album by country music band Alabama, released in 1983.

 All three singles from this album — "The Closer You Get", "Lady Down on Love" and "Dixieland Delight" — reached Number One on the Hot Country Songs charts in
1983.

 "She Put the Sad in All His Songs" was also recorded by Ronnie Dunn (who formed the duo Brooks & Dunn with Kix Brooks in 1991) and was released by him as a
single in 1983.
</item 17>

<item 18>
Souther–Hillman–Furay Band
The Souther Hillman Furay Band (SHF) was a country rock supergroup led by singer-songwriters Richie Furay (Buffalo Springfield, Poco), Chris Hillman (The Byrds,
The Flying Burrito Brothers, Manassas), and J.D. Souther (Longbranch Pennywhistle, noted songwriter for Linda Ronstadt and the Eagles).

 The band recorded two albums during the 1970s before breaking up due to disagreements between the members.
</item 18>

<item 19>
Burn Your Playhouse Down – The Unreleased Duets
Burn Your Playhouse Down – The Unreleased Duets is the 60th and final studio album by American country music singer George Jones released on August 19, 2008 on
the Bandit Records label.

 It features duets never before released, including some that were cut from his 1994 duets album "The Bradley Barn Sessions".

 The only new recording in the collection is "You And Me And Time", a song Jones recorded with his daughter by Tammy Wynette, Georgette.

 A music video accompanied the song.

 The album features several duets with artist from outside the country music pantheon, including Mark Knopfler, Leon Russell, and Keith Richards.

 The album peaked at number 15 on the Billboard country albums chart.

 Of the album's title track, Andrew Meuller of "Uncut" opined in July 2013, "The segue from Richards trying to sing like Jones to Jones actually singing like
Jones is hilarious."
</item 19>

<item 20>
Lonesome Pine Fiddlers
In 1954, Charlie did a session, playing lead guitar, with the Stanley Brothers and also another one on RCA with the Fiddlers, although he was not otherwise
working with them at the time.

 He also worked briefly as a sideman with the Osborne Brothers, although he did not record with them.

 By 1958, Charlie (electric lead guitar) and his wife, Lee (electric bass), had rejoined Ezra and Curly Ray in the Lonesome Pine Fiddlers, who were
experimenting with a more modern sound and working a TV show in Huntington, West Virginia, in addition to daily radio in Pikeville.

 In his later years, Charlie was with the Stanley Brothers.

 Curly Ray also played with the Stanley Brothers at a different time as their fiddler.

 Curly Ray was one of the best fiddlers in Bluegrass.

 This most talented family of musicians were the best, surpassed by none.
</item 20>
=== END ITEM id=67fe7c831eac6142 ===
