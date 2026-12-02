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

=== ITEM id=a2ecbf86c4437673 ===
Gold sentences and facts:
Sentence 0: The official music video for the song was directed by P.R. Brown and produced by Steve Lamar . The video was filmed along the Californian coast at The Inn at Newport Ranch , a resort and cattle ranch to the north of San Francisco . It features Brown and his duet partner Lauren Alaina singing along the coast . It was released on May 14 , 2017 . An earlier lyric video was first released on May 4 , 2017 , and shows Brown and Alaina cruising down a road .
  Fact 0.0: The official music video for the song was directed by P.R. Brown.
  Fact 0.1: The official music video for the song was produced by Steve Lamar.
  Fact 0.2: The video was filmed along the Californian coast at The Inn at Newport Ranch.
  Fact 0.3: The Inn at Newport Ranch is a resort and cattle ranch.
  Fact 0.4: The Inn at Newport Ranch is north of San Francisco.
  Fact 0.5: The video features Brown and his duet partner Lauren Alaina singing along the coast.
  Fact 0.6: The video was released on May 14, 2017.
  Fact 0.7: An earlier lyric video was first released on May 4, 2017.
  Fact 0.8: The earlier lyric video shows Brown and Alaina cruising down a road.

Retrieved items:
<item 1>
I Am Not a Robot
The music video starts with an unfocused view of headlights on a road . It zooms out to show Diamandis with white painted hair , and a white dress with one
feathered sleeve , on the Hollywood Walk of Fame . Diamandis walks down the street while singing the song , and blurred - face bystanders around her make way ,
stare , or go their way . Near the end , the camera shows Diamandis 's white heels and white paint on her legs . At the end , Diamandis laughs , the camera
follows her , and reveals the camera crew and the window of a shop .
</item 1>

<item 2>
What Ifs
Jump up ^ Bjorke , Matt ( January 3 , 2018 ) . `` Top 30 Country Digital Singles Chart : January 3 , 2018 '' . Roughstock . Retrieved January 14 , 2017 . ^ Jump
up to : Bjorke , Matt ( March 6 , 2018 ) . `` The Top 30 Digital Country Singles : March 5 , 2018 '' . Roughstock . Retrieved March 11 , 2018 . Jump up ^ ``
Watch Kane Brown , Lauren Alaina 's Picturesque ' What Ifs ' Video '' . Rolling Stone . May 15 , 2017 . Jump up ^ Kimble , Lindsay ( May 4 , 2017 ) . `` From
Middle School Chorus to Nashville , Kane Brown and Lauren Alaina Team Up for Duet ' What Ifs ' '' . Jump up ^ `` Kane Brown Chart History ( Canadian Hot 100 )
'' . Billboard . Retrieved October 24 , 2017 . Jump up ^ `` Kane Brown Chart History ( Canada Country ) '' . Billboard .
</item 2>

<item 3>
Stranger Things
Director of photography Tim Ives shot the first season with Leica lens and the 6K Red Scarlet Dragon to `` make sure that our images had the soft and round
tones that are in ' 80s films '' ; this is achieved through digital image processing . Ives said that these cameras allow them to create an adaptable quality to
the recorded film that is adaptable to a wide range of viewing experiences , including support for newer and future television technologies such as high dynamic
range video that was just becoming adopted at the time of filming . Filming for the second season began on November 7 , 2016 , once again in and around the
Atlanta Metro area . While parts of Season 2 were set in Pittsburgh , Pennsylvania , these were actually filmed in downtown Atlanta , with skylines of
Pittsburgh added in post-production . Andrew Stanton , director of Pixar 's Finding Nemo and WALL - E , directed the fifth and sixth episodes of the second
season . Levy stated that Stanton was a big fan of the show and called up Levy , offering his directorial abilities for the show . Rebecca Thomas directed the
seventh episode of the season .
</item 3>

<item 4>
Catch Me If You Can
Locations included Burbank , Downey , New York City , LA / Ontario International Airport ( which doubled for Miami International Airport ) , Quebec City and
Montreal . The film was shot in 147 locations in only 52 days . DiCaprio reflected , `` Scenes that we thought would take three days took an afternoon '' .
Filming ran from April 25 -- 30 in Park Avenue , just outside the Waldorf - Astoria Hotel . Production moved to Orange , New Jersey and returned to Brooklyn for
bank and courthouse scenes . Shooting also took place at the TWA Flight Center at John F. Kennedy International Airport . Quebec City was chosen for its
European character and French feel . Place Royale , within Old Quebec , stands for Montrichard -- the church in the background of the arrest scene is Notre -
Dame - des - Victoires . Filming ended on May 12 in Montreal . Music ( edit ) Main article : Catch Me If You Can ( soundtrack ) The film 's soundtrack was
released on December 10 , 2002 by DreamWorks Records . The original score was composed and conducted by John Williams .
</item 4>

<item 5>
Flight (Grey's Anatomy)
I 've done very little greenscreen work , but it 's just a pooper . I do n't care how much you blow that fan on my face , there 's not a helicopter coming at me
. It 's really hard to manufacture the clear reality of what that is , but when you are on a mountain and you are freezing , you 're freezing . '' -- Oh 's
impressions on shooting in the mountains The episode was written by Shonda Rhimes , and directed by Rob Corn . Featured music included The Paper Kites ' ``
Featherstone '' and Feist 's ' Graveyard `` . Filming took place in Big Bear Lake , California , a location previously used in the seventh season for Yang and
Shepherd 's fishing trip . Commenting on the filming conditions , Leigh said : `` It would rain and be sunny and hot . I never died before ( on camera ) . That
sounds funny saying that . I think everyone has an emotional wellspring and that happened to be a moment where I was sprung . Everybody was very accommodating
-- the crew , cast .
</item 5>

<item 6>
What Ifs
The song is the first No. 1 on the chart for both Brown and Alaina . The following week , for charts dated October 28 , 2017 , `` What Ifs '' stayed at number
one , as well as topping the Country Airplay and Country Streaming Songs charts . Together with the release of the deluxe edition of the album which also
reached number on Top Country Albums , and another number one for a new track `` Heaven '' on digital sales , Brown became the first artist to have simultaneous
number ones on all five main country charts . The song was certified Platinum by the RIAA on October 2 , 2017 . It was the third most - consumed country song of
2017 , with 1,551,000 including streams ( 599,000 in pure sale ) sold in the year . It has sold 679,000 copies in the US as of March 2018 . Music video ( edit )
The official music video for the song was directed by P.R. Brown and produced by Steve Lamar . The video was filmed along the Californian coast at The Inn at
Newport Ranch , a resort and cattle ranch to the north of San Francisco .
</item 6>

<item 7>
What Ifs
It features Brown and his duet partner Lauren Alaina singing along the coast . It was released on May 14 , 2017 . An earlier lyric video was first released on
May 4 , 2017 , and shows Brown and Alaina cruising down a road . Chart performance ( edit ) Weekly charts ( edit ) Chart ( 2017 ) Peak position Canada (
Canadian Hot 100 ) 45 Canada Country ( Billboard ) US Billboard Hot 100 26 US Country Airplay ( Billboard ) US Hot Country Songs ( Billboard ) Year - end charts
( edit ) Chart ( 2017 ) Position US Billboard Country Airplay 7 US Billboard Hot Country Songs US Billboard Hot 100 72 Certifications and sales ( edit ) Region
Certification Certified units / Sales Canada ( Music Canada ) Platinum 80,000 United States ( RIAA ) Platinum 679,000 sales figures based on certification alone
shipments figures based on certification alone References ( edit ) Jump up ^ Dukes , Billy ( January 24 , 2017 ) . `` Kane Brown ( Feat . Lauren Alaina ) , '
What Ifs ' ( Listen ) '' . Taste of Country .
</item 7>

<item 8>
What Ifs
Jump up ^ `` Country Airplay '' . Billboard . March 4 , 2017 . Jump up ^ Asker , Jim ( October 10 , 2017 ) . `` Kane Brown 's ' What Ifs ' Featuring Lauren
Alaina Tops Hot Country Songs , Stopping Sam Hunt 's Record Run '' . Billboard . Jump up ^ Bjorke , Matt ( October 17 , 2017 ) . `` Top 30 Digital Country Chart
: October 17 , 2017 '' . Roughstock . Retrieved October 17 , 2017 . ^ Jump up to : `` American single certifications -- Kane Brown -- What Ifs '' . Recording
Industry Association of America . Retrieved October 17 , 2017 . If necessary , click Advanced , then click Format , then select Single , then click SEARCH Jump
up ^ Rau , , Nate ( January 4 , 2018 ) . `` Revealed : Country music 's most listened to artists in 2017 '' . Tennessean . USA Today . Jump up ^ Bjorke , Matt (
January 3 , 2018 ) .
</item 8>

<item 9>
What Ifs
According to Brown , another song was going to be used in the album , however , he was asked so much about `` What Ifs '' on social media that it was then
decided that the song should be included in the album . Composition ( edit ) The song is in the key of G minor with a moderately fast tempo of approximately 126
beats per minute . It follows the chord progression Gm - B ♭ - F. Brown 's vocals range from F - B ♭ . Commercial performance ( edit ) The song sold 6,000
downloads in the US the week the album was released on December 2 , 2016 , allowing it to chart at number 37 on the US Billboard Hot Country Songs chart . The
song first entered the US Billboard Country Airplay chart for the week of March 4 , 2017 at number 60 . It reached No. 1 on Hot Country Songs in October 2017 ,
ending the record breaking 34 - week reign of Sam Hunt 's `` Body Like a Back Road '' . The song is the first No. 1 on the chart for both Brown and Alaina .
</item 9>

<item 10>
What Ifs
What Ifs - wikipedia What Ifs Jump to : navigation , search `` What Ifs '' Single by Kane Brown featuring Lauren Alaina from the album Kane Brown Released
February 6 , 2017 ( 2017 - 02 - 06 ) Format Digital download Genre Country Length 3 : 08 Label RCA Nashville Songwriter ( s ) Kane Brown Matthew McGinn Jordan
Schmidt Producer ( s ) Dann Huff Kane Brown singles chronology `` Thunder in the Rain '' ( 2016 ) `` What Ifs '' ( 2017 ) `` Heaven '' ( 2017 ) `` Thunder in
the Rain '' ( 2016 ) `` What Ifs '' ( 2017 ) `` Heaven '' ( 2017 ) Lauren Alaina singles chronology `` Road Less Traveled '' ( 2016 ) Road Less Traveled 2016 ``
What Ifs '' ( 2017 ) What Ifs2017 `` Doin ' Fine '' ( 2017 ) Doin ' Fine 2017 `` What Ifs '' is a song recorded by American country music singer Kane Brown
featuring Lauren Alaina for his self - titled debut album .
</item 10>

<item 11>
What Ifs
Taste of Country . ^ Jump up to : Konicki , Lisa ( February 8 , 2017 ) . `` Kane Brown 's Current Single , `` What Ifs , '' With Lauren Alaina Almost Did n't
Make The Album `` . Nash Country Daily . Jump up ^ Freeman , Jon ( December 2 , 2016 ) . `` Kane Brown on Personal New Album , Why He Wo n't Sing First Hit :
Ram Report '' . Rolling Stone . ^ Jump up to : Asker , Jim ( October 17 , 2017 ) . `` Kane Brown Becomes First Artist To Simultaneously Lead Five Country Charts
'' . Billboard . Jump up ^ `` ' What Ifs ' sheet music '' . MusicNotes.com . Retrieved 5 February 2018 . Jump up ^ Bjorke , Matt ( December 13 , 2016 ) . `` Top
30 Digital Country Singles Chart : December 13 , 2016 '' . Roughstock . Retrieved February 5 , 2017 . Jump up ^ `` Country Airplay '' . Billboard .
</item 11>

<item 12>
Super Bowl LI halftime show
George Clayton Lead Tech : Robb Minnotte Tech : Matt Geneczko , Jeff Anderson Network Designer : Chris Conti Lead Spot Op : Tim Altman , George Sennerfelder ,
John Washburton Lead Spot Tech : Quinn Smith Assistant Lighting Director : Megan Seibel Fiber Tech : Alex Ward Art design team Art Directors : Shelley Rodgers ,
Lindsey Breslauer Set and CAD Designers : Maria Maria Garcia , Bruno Oliveira , Evan Alexander , Assistant Art Director : Lucas Ingram Stage video and
projection crew LED Technicians : Gary Madura , Luke Pilato , Rod Silhanek , Michael Spencer Media Server Operator : Jason Rudolph Media Server Technician : Tim
Nauss Intel Shooting Star drone team Lead Technical Engineer : Daniel Gurden Software Development Engineer ( Programmer ) : Tobias Gurden General Manager of
Drone Light Shows : Natalie Cheung Project Manager : Madeline Ong Pilot In Command : Clay Coleman , Pilot In Command Hardware Engineer : Tobi Lang All Access
Staging & Productions crew All Access Staging Supervisor : Tim Fallon Project Manager : Tommy Rose Manufacturing Design : Erik Eastland Automation Technician
and Fabrication Lead : Fidel Garza Head Carpenter : Roger Cabot Staging Technicians : Kyle Duarte , Jesus Arroyo ,
</item 12>

<item 13>
What Ifs
The song was released with the album through RCA Nashville and was serviced to radio as the third single on February 6 , 2017 . Contents ( hide ) 1 Background 2
Composition 3 Commercial performance 4 Music video 5 Chart performance 5.1 Weekly charts 5.2 Year - end charts 6 Certifications and sales 7 References
Background ( edit ) The song was written by Brown with Matthew McGinn and Jordan Schmidt . The song is about a couple where the question `` what if '' is asked
repeatedly about what would happen in their relationship . It features a duet with Lauren Alaina , a school friend from Lakeview - Fort Oglethorpe High School
when he was living in Fort Oglethorpe , Georgia . According to Brown , the song was initially not intended to be a duet , he said : `` Once we decided on adding
a woman to `` What Ifs , '' I knew that I wanted Lauren to sing it , and , of course , she killed it . ''
</item 13>

<item 14>
I Am Not a Robot
Music video ( edit ) Diamandis in the music video for `` I Am Not a Robot '' The music video for `` I Am Not a Robot '' was directed by Rankin & Chris Cottam
and was released onto YouTube on 24 June 2009 . The music video features Diamandis in five scenes : one with her covered in black oil and glitter , one made -
up in black , green and pink body paint , one with diamond lips and eyelids , one with the green , pink , and black body paint smeared , and lastly just her as
her normal self . Each sequence shows Diamandis in the centre of the screen with either a starry , grey , white or black background whilst singing to the camera
. Diamandis explained in an interview on Scott Mills 's BBC Radio 1 show that the black oil reacted to her skin and it took forty minutes to rub off . It also
took her eighteen hours to get all of her make - up done for the video . An alternative version of the video was shot on Los Angeles ' Hollywood Boulevard and
released on 14 April 2010 .
</item 14>

<item 15>
What Ifs
Music Canada . Retrieved February 8 , 2018 . Preceded by `` Body Like a Back Road '' by Sam Hunt Billboard Hot Country Songs number - one single October 21 --
November 11 , 2017 Succeeded by `` When It Rains It Pours '' by Luke Combs Preceded by `` All the Pretty Girls '' by Kenny Chesney Billboard Country Airplay
number - one single October 28 , 2017 Kane Brown Studio albums Kane Brown ( 2016 ) EPs Closer ( 2015 ) Chapter 1 ( 2016 ) Singles `` Do n't Go City on Me '' ``
Used to Love You Sober '' `` What Ifs '' `` Heaven '' Lauren Alaina Studio albums Wildflower Road Less Traveled EPs Lauren Alaina Singles `` Like My Mother Does
'' `` Georgia Peaches '' `` Eighteen Inches '' `` Barefoot and Buckwild '' `` Next Boyfriend '' `` Road Less Traveled '' `` Doin ' Fine '' Other singles `` My
Grown Up Christmas List '' `` What Ifs '' Retrieved from `` https://en.wikipedia.org/w/index.
</item 15>

<item 16>
Salton Sea
Transportation Water Index of articles Regions Antelope Valley Big Sur California Coast Ranges Cascade Range Central California Central Coast Central Valley
Channel Islands Coachella Valley Coastal California Conejo Valley Cucamonga Valley Death Valley East Bay ( SF Bay Area ) East County ( SD ) Eastern California
Emerald Triangle Gold Country Great Basin Greater San Bernardino Inland Empire Klamath Basin Lake Tahoe Greater Los Angeles Los Angeles Basin Lost Coast Mojave
Desert Mountain Empire North Bay ( SF ) North Coast North Coast ( SD ) Northern California Owens Valley Oxnard Plain Peninsular Ranges Pomona Valley Sacramento
Valley Salinas Valley San Fernando Valley San Francisco Bay Area San Francisco Peninsula San Gabriel Valley San Joaquin Valley Santa Clara Valley Santa Clara
River Valley Santa Clarita Valley Santa Ynez Valley Shasta Cascade Sierra Nevada Silicon Valley South Bay ( LA ) South Bay ( SD ) South Bay ( SF ) South Coast
Southern Border Region Southern California Transverse Ranges Tri-Valley Victor Valley Wine Country Metro regions Metropolitan Fresno Los Angeles metropolitan
area Greater Sacramento San Bernardino - Riverside metropolitan area San Francisco metropolitan area San Diego -- Tijuana Counties Alameda Alpine Amador Butte
Calaveras Colusa Contra Costa Del Norte El Dorado Fresno Glenn Humboldt Imperial Inyo Kern Kings Lake Lassen
</item 16>

<item 17>
What Ifs
wikipedia.org/w/index.php?title=What_Ifs&oldid=838232791 '' Categories : 2016 songs 2017 singles Kane Brown songs Lauren Alaina songs RCA Records Nashville
singles Vocal duets Song recordings produced by Dann Huff Songs written by Jordan Schmidt Billboard Hot Country Songs number - one singles Hidden categories :
Music infoboxes with deprecated parameters Articles with hAudio microformats Singlechart usages for Canada Singlechart called without song Singlechart usages
for Billboardcanadacountry Singlechart usages for Billboardhot100 Singlechart usages for Billboardcountryairplay Singlechart usages for Billboardcountrysongs
Certification Table Entry usages for Canada Certification Table Entry usages for United States Talk Contents About Wikipedia Español Edit links This page was
last edited on 25 April 2018 , at 18 : 59 . About Wikipedia
</item 17>

<item 18>
What Ifs
Jump up ^ `` Kane Brown Chart History ( Canada Country ) '' . Billboard . Retrieved November 14 , 2017 . Jump up ^ `` Kane Brown Chart History ( Hot 100 ) '' .
Billboard . Retrieved October 24 , 2017 . Jump up ^ `` Kane Brown Chart History ( Country Airplay ) '' . Billboard . Retrieved October 17 , 2017 . Jump up ^ ``
Kane Brown Chart History ( Hot Country Songs ) '' . Billboard . Retrieved October 10 , 2017 . Jump up ^ `` Country Airplay Songs -- Year - End 2017 '' .
Billboard . Retrieved December 18 , 2017 . Jump up ^ `` Hot Country Songs -- Year - End 2017 '' . Billboard . Retrieved December 18 , 2017 . Jump up ^ `` Hot
100 Songs -- Year - End 2017 '' . Billboard . Retrieved December 12 , 2017 . Jump up ^ `` Canadian single certifications -- Kane Brown -- What Ifs '' . Music
Canada .
</item 18>

<item 19>
Can't Get You Out of My Head
The music video served as an inspiration for Morley while writing his book Words and Music : the history of pop in the shape of a city . In the book , Morley ``
turned the lonely drive she ( Minogue ) made in the song 's video towards a city ( ... ) into a fictional history of music , '' referring to the opening
sequence of the music video . The critic takes a ride with Minogue through a city and encounters various musicians and artists like the ghost of Elvis Presley ,
and Madonna , Kraftwerk , and ( Ludwig ) Wittgenstein . Academics Diane Railton and Paul Weston , in their 2005 essay Naughty Girls and Red Blooded Women (
Representations of Female Heterosexuality in Music Video ) , contrasted the music video of `` Ca n't Get You Out of My Head '' with that of American singer
Beyoncé 's 2003 single `` Baby Boy . ''
</item 19>

<item 20>
21 Guns (song)
After spending the previous week at number 3 , the video peaked at number one on VH1 Top 20 Countdown on August 22 , 2009 and again on September 19 , 2009 . It
also won `` Best Rock Video '' , `` Best Direction in a Video '' and `` Best Cinematography in a Video '' for the 2009 MTV Video Music Awards . The video takes
place with the band and the album 's two protagonists Christian ( Josh Boswell ) and Gloria ( Lisa Stelly ) taking refuge in a white room after robbing a bank .
The police arrive outside the room and open fire through the window , to the couple 's terror . As bullets rain through the room , the band continues playing .
Gloria picks up the phone and throws it into a fish tank . As the bullets continue to fly and tear apart the room , Christian and Gloria become calm and walk
toward each other , unharmed by the bullets . They embrace and kiss as the room goes dark , recreating the 21st Century Breakdown cover art . As the song ends ,
the room lights up again , and they are still uninjured .
</item 20>
=== END ITEM id=a2ecbf86c4437673 ===

=== ITEM id=c8bbcd7e99754488 ===
Gold sentences and facts:
Sentence 0: Edward Sharpe and the Magnetic Zeros is an American folk rock band formed in Los Angeles, California in 2007.
  Fact 0.0: Edward Sharpe and the Magnetic Zeros is an American folk rock band.
  Fact 0.1: Edward Sharpe and the Magnetic Zeros was formed in Los Angeles, California.
  Fact 0.2: Edward Sharpe and the Magnetic Zeros was formed in 2007.
Sentence 1: Louis XIV is an American rock band from San Diego, California.
  Fact 1.0: Louis XIV is an American rock band.
  Fact 1.1: Louis XIV is from San Diego, California.
Sentence 2:  The band has released four EPs between 2003 and 2007, and three albums between 2003 and 2008, the latter two of which were distributed by Atlantic Records.
  Fact 2.0: The band released four EPs between 2003 and 2007.
  Fact 2.1: The band released three albums between 2003 and 2008.
  Fact 2.2: Two of the band's three albums, the latter two, were distributed by Atlantic Records.

Retrieved items:
<item 1>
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
</item 1>

<item 2>
Let Rock Rule Tour
The Let Rock Rule Tour was a concert tour by American hard rock band Aerosmith that featured Slash (with Myles Kennedy and the Conspirators) as the opening act.

 The tour sent both acts to various locations across North America from July to September 2014 and included two festival concerts and eighteen regular concerts.

 In addition, Aerosmith performed a private show in the middle of the tour.

 Slash with Myles Kennedy & the Conspirators did not perform at Rock Fest in Wisconsin or at the private show, but performed at all of the other concerts.
</item 2>

<item 3>
Subatomic Sound System
Founded in 1999 by John Emch and Noah Shachtman, Subatomic Sound System brought together musicians, producers, DJs and visual artists from a variety of
backgrounds and traditions primarily based in New York City and Brooklyn to form a record label and collective that built on a combination of new music
technology and traditional instruments to produce music across a variety of genres, often combining genres, in an effort to adapt 1970s’ Jamaican sound system
culture and dub studio techniques to current music genres and forms of live performance.

 In fall 2008, Subatomic Sound System garnered international attention for a limited edition vinyl 12" featuring their collaboration with Vienna's
Dubblestandart and dub inventor Lee "Scratch" Perry, releasing the first songs from Perry in the dubstep genre, one of the first recorded examples of a tangible
connection between the popular UK based electronic genre that emerged in the begin of the first decade of the 21st century and the Jamaican dub from the 1970s
where dubstep's origins were rooted and which had been primarily originated by Perry himself.

 Beginning in 2008, Subatomic Sound System started hosting weekly radio shows on 91.5fm, Radio New York and webcast on Brooklyn Radio.
</item 3>

<item 4>
Alexander (Alex Ebert album)
Alexander is the first solo album by American musician Alex Ebert, lead singer of Edward Sharpe and the Magnetic Zeros and Ima Robot.

 It was released on March 1, 2011 under the Community Records label.

 The song "Truth" was featured in the season 4 premiere of AMC's "Breaking Bad" titled "Box Cutter".
</item 4>

<item 5>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 5>

<item 6>
Orpheo McCord
Orpheo McCord (born 1979) is an American drummer and percussionist.

 He is an original member of Edward Sharpe and the Magnetic Zeros, and a former member of The Fall, Fool's Gold and Cass McCombs.
</item 6>

<item 7>
Beasts of Bourbon
Beasts of Bourbon are an Australian alternative rock, blues rock band formed in August 1983, with James Baker on drums (ex-Hoodoo Gurus), Spencer P. Jones on
guitar (The Johnnys), Tex Perkins on vocals (Dum Dums), Kim Salmon on guitar and Boris Sujdovic on bass guitar (both ex-The Scientists).

 Except for mainstays, Jones and Perkins, the line-up has changed as the group splintered and reformed several times.

 Their debut album, "The Axeman's Jazz" (July 1984), was the best selling Australian alternative rock album for 1984.

 Their debut single, "Psycho", is a cover version of the Leon Payne original, and was the best selling Australian alternative rock single for that year.

 However the group disbanded by mid-1985 and each member pursued other musical projects.

 They reformed in 1987 and issued a second album, "Sour Mash", in December 1988 on Red Eye Records.

 According to rock music historian, Ian McFarlane, it "virtually redefined the parameters of guitar-based rock'n'roll.
</item 7>

<item 8>
Edward Sharpe and the Magnetic Zeros (album)
Edward Sharpe and the Magnetic Zeros is the third album by Edward Sharpe and the Magnetic Zeros.

 It was released on July 23, 2013 in North America and was released on July 29, 2013 around the world through Vagrant Records, Rough Trade Records and Communion
Records.

 Frontman Alex Ebert stated that "These songs mean everything to me - It's the rawest, most liberated, most rambunctious stuff we've done."
</item 8>

<item 9>
The Shins
The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.

 The band's current lineup consists of James Mercer (vocals, guitar, songwriter), Jon Sortland (drums), Mark Watrous (guitar), Casey Foubert (guitar), Yuuki
Matthews (bass), and Patti King (keyboards).

 The band is based in Portland, Oregon.
</item 9>

<item 10>
Bullmoose
Bullmoose (aka Zach Dobbins) is a Canadian rock band formed in Elgin, Ontario in 1996.

 Three of the original members continue in the band, which today is based in Montreal.

 They include twin brothers Jeff Cowan (drums/vocals) and Seamus Cowan (bass/vocals) from Westport, Ontario and Eric Lawrance (guitar/vocals) from Delta,
Ontario, who launched the band when they attended school at Montreal.

 The band performs in the rock music genre, citing experimental influences of the late 1960s and early 1970s.
</item 10>

<item 11>
The Halo Method
The Halo Method Is an American rock supergroup, formed in 2012 in Hollywood, California.

 It consisted of guitarist Ben Moody (We Are the Fallen, ex-Evanescence), drummer Miles McPherson, vocalist Lukas Rossi (ex-Rock Star Supernova, ex-Daylight
Division) and bassist Josh Newell (ex-In This Moment).
</item 11>

<item 12>
Sanctuary (band)
Sanctuary is an American heavy metal band founded in Seattle in 1985.

 They split up in 1992, but reformed 18 years later.

 The band consists of Warrel Dane (vocals), Lenny Rutledge (guitar), Nick Cordle (guitar), George Hernandez (bass), and Dave Budbill (drums).

 To date, they have released four studio albums and one live EP.
</item 12>

<item 13>
The White Stripes
The White Stripes were an American rock duo formed in 1997 in Detroit, Michigan.

 The group consisted of Jack White (songwriter, vocals, guitar, piano, and mandolin) and Meg White (drums and vocals).

 After releasing several singles and three albums within the Detroit music scene, The White Stripes rose to prominence in 2002, as part of the garage rock
revival scene.

 Their successful and critically acclaimed albums "White Blood Cells" and "Elephant" drew attention from a large variety of media outlets in the United States
and the United Kingdom, with the single "Seven Nation Army" and its guitar line becoming their signature song.

 The band recorded two more albums, "Get Behind Me Satan" in 2005 and "Icky Thump" in 2007, and dissolved in 2011 after a lengthy hiatus from performing and
recording.
</item 13>

<item 14>
Lingdian
Zero Band () are a Chinese rock band from Inner Mongolia.

 The lead singer is Zhou Xiaoou (周晓鸥).

 The English name "Zero Band" was used in Beijing concert advertisements, though the band did not originally use an English name; the name has also been
translated as "Point Zero" in some older English publications.

 The band appeared on the Jingwen label in China, but were licensed outside China by JVC.

 One of the top Beijing bands at the end of the 1990s, Lingdian originally suffered the same resistance from government-owned venues as other indigenous PRC
rock bands.
</item 14>

<item 15>
Vector (band)
Vector was a rock band formed in Sacramento, California in the early 1980s by Jimmy Abegg, Steve Griffith and Charlie Peacock.

 The band had several drummers over the years, including Aaron Smith and Bruce Spencer, both of whom also played drums for The 77s.
</item 15>

<item 16>
Louis XIV (band)
Louis XIV is an American rock band from San Diego, California.

 The band has released four EPs between 2003 and 2007, and three albums between 2003 and 2008, the latter two of which were distributed by Atlantic Records.

 The band broke up in 2009, but in 2013, in an interview with The Reno Dispatch, Jason Hill confirmed that the band had decided to reunite.
</item 16>

<item 17>
PersonA
PersonA (pronounced "Persona") is the fourth studio album by the band Edward Sharpe and the Magnetic Zeros.

 It was released on April 15, 2016.
</item 17>

<item 18>
Of Montreal
of Montreal is an American experimental pop band from Athens, Georgia.

 It was founded by frontman Kevin Barnes in 1996, named after a failed romance between Barnes and a woman "of Montreal."

 The band is identified as part of the Elephant 6 collective.

 Throughout its existence, of Montreal's musical style has evolved considerably and drawn inspiration from numerous 1960s psychedelic pop acts.
</item 18>

<item 19>
Edward Sharpe and the Magnetic Zeros
Edward Sharpe and the Magnetic Zeros is an American folk rock band formed in Los Angeles, California in 2007.

 The group is led by lead singer Alex Ebert.

 The band's name is based on a story Ebert wrote in his youth, about a messianic figure named Edward Sharpe.

 Drawing from roots rock, folk, gospel, and psychedelic music, the band's image and sound evoke the hippie movement of the 1960s and 1970s.

 The group's first show was played July 18, 2007 at The Troubadour in West Hollywood, California.

 Their first studio album, "Up from Below", was released on July 7, 2009 on Community Records and featured the popular single "Home".

 The group released their second full-length album, "Here", on May 29, 2012, and third album, "Edward Sharpe and the Magnetic Zeros", on July 23, 2013.

 Their fourth studio album, "PersonA", was released in April 2016.
</item 19>

<item 20>
Here Comes Louis Smith
Here Comes Louis Smith is the debut album by American trumpeter Louis Smith recorded in 1958 and released on the Blue Note label.

 Originally recorded for the Transition label, the company went out of business shortly afterwards and before the recording could be released.

 The album masters were acquired by Blue Note's Alfred Lion.
</item 20>
=== END ITEM id=c8bbcd7e99754488 ===

=== ITEM id=45949b5c1faf78e0 ===
Gold sentences and facts:
Sentence 0: Cast Character Rank / Position Seasons Notes Regular Recurring Guest Christopher Meloni Elliot Stabler Detective 1 -- 12 Mariska Hargitay Olivia Benson Lieutenant 1 -- Richard Belzer John Munch DA Investigator 1 -- 15 15 , 17 Dann Florek Donald Cragen Captain 1 -- 15 16 Michelle Hurd Monique Jeffries Detective 1 -- 2 Stephanie March Alexandra Cabot Assistant District Attorney 2 -- 5 , 11 2 , 10 , 13 6 Ice - T Odafin `` Fin '' Tutuola Detective 2 -- Tamara Tunie Melinda Warner Medical Examiner 7 -- 12 2 -- 6 , 13 -- 17 19 B.D. Wong George Huang FBI Special Agent 4 -- 12 2 -- 3 13 -- 15 , 17 Diane Neal Casey Novak Senior Assistant District Attorney 5 -- 9 13 12 Adam Beach Chester Lake Detective 9 8 Michaela McManus Kim Greylek Assistant District Attorney 10 Danny Pino Nick Amaro Detective 13 -- 16 Kelli Giddish Amanda Rollins Detective 13 -- Raúl Esparza Rafael Barba Assistant District Attorney 15 -- 14 Peter Scanavino Dominick Carisi Jr . Detective 16 -- 16
  Fact 0.0: Christopher Meloni plays Elliot Stabler.
  Fact 0.1: Elliot Stabler is a Detective.
  Fact 0.2: Christopher Meloni's season entry is 1 to 12.
  Fact 0.3: Mariska Hargitay plays Olivia Benson.
  Fact 0.4: Olivia Benson is a Lieutenant.
  Fact 0.5: Mariska Hargitay's season entry starts at season 1.
  Fact 0.6: Richard Belzer plays John Munch.
  Fact 0.7: John Munch is a DA Investigator.
  Fact 0.8: Richard Belzer's season entries are 1 to 15 and 15 and 17.
  Fact 0.9: Dann Florek plays Donald Cragen.
  Fact 0.10: Donald Cragen is a Captain.
  Fact 0.11: Dann Florek's season entries are 1 to 15 and 16.
  Fact 0.12: Michelle Hurd plays Monique Jeffries.
  Fact 0.13: Monique Jeffries is a Detective.
  Fact 0.14: Michelle Hurd's season entry is 1 to 2.
  Fact 0.15: Stephanie March plays Alexandra Cabot.
  Fact 0.16: Alexandra Cabot is an Assistant District Attorney.
  Fact 0.17: Stephanie March's season entries are 2 to 5, 11, 2, 10, 13, and 6.
  Fact 0.18: Ice - T plays Odafin "Fin" Tutuola.
  Fact 0.19: Odafin "Fin" Tutuola is a Detective.
  Fact 0.20: Ice - T's season entry starts at season 2.
  Fact 0.21: Tamara Tunie plays Melinda Warner.
  Fact 0.22: Melinda Warner is a Medical Examiner.
  Fact 0.23: Tamara Tunie's season entries are 7 to 12, 2 to 6, 13 to 17, and 19.
  Fact 0.24: B.D. Wong plays George Huang.
  Fact 0.25: George Huang is an FBI Special Agent.
  Fact 0.26: B.D. Wong's season entries are 4 to 12, 2 to 3, 13 to 15, and 17.
  Fact 0.27: Diane Neal plays Casey Novak.
  Fact 0.28: Casey Novak is a Senior Assistant District Attorney.
  Fact 0.29: Diane Neal's season entries are 5 to 9, 13, and 12.
  Fact 0.30: Adam Beach plays Chester Lake.
  Fact 0.31: Chester Lake is a Detective.
  Fact 0.32: Adam Beach's season entries are 9 and 8.
  Fact 0.33: Michaela McManus plays Kim Greylek.
  Fact 0.34: Kim Greylek is an Assistant District Attorney.
  Fact 0.35: Michaela McManus's season entry is 10.
  Fact 0.36: Danny Pino plays Nick Amaro.
  Fact 0.37: Nick Amaro is a Detective.
  Fact 0.38: Danny Pino's season entry is 13 to 16.
  Fact 0.39: Kelli Giddish plays Amanda Rollins.
  Fact 0.40: Amanda Rollins is a Detective.
  Fact 0.41: Kelli Giddish's season entry starts at season 13.
  Fact 0.42: Raúl Esparza plays Rafael Barba.
  Fact 0.43: Rafael Barba is an Assistant District Attorney.
  Fact 0.44: Raúl Esparza's season entry is 15 to 14.
  Fact 0.45: Peter Scanavino plays Dominick Carisi Jr.
  Fact 0.46: Dominick Carisi Jr. is a Detective.
  Fact 0.47: Peter Scanavino's season entry is 16 to 16.

Retrieved items:
<item 1>
*Law & Order: Special Victims Unit* is an American English-language police procedural, legal drama, and thriller created by Dick Wolf. At the time described, it
had 19 seasons and 421 episodes. Season 19 premiered on NBC on September 27, 2017, with nine episodes listed. Mariska Hargitay, Kelli Giddish, Ice-T, Peter
Scanavino, and Raúl Esparza starred. Michael Chernuchin became showrunner,
</item 1>

<item 2>
Law & Order: Special Victims Unit
Wong , Stephanie March Cast of season 9 ( 2007 -- 08 ) , from left : Diane Neal , Wong , Tamara Tunie , Meloni , Florek , Hargitay , Ice - T , Belzer , Adam
Beach Cast of season 10 ( 2008 -- 09 ) from left : Michaela McManus , Wong , Tunie , Meloni , Hargitay , Florek , Belzer , Ice - T The cast of season 15 ( 2013
-- 2014 ) from left : Raúl Esparza , Florek , Danny Pino , Hargitay , Kelli Giddish , Belzer , Ice - T The cast of seasons 17 -- 18 ( 2015 -- 2017 ) . from left
: Esparza , Giddish , Hargitay , Ice - T , Peter Scanavino Casting for the lead characters of Law & Order : Special Victims Unit occurred in the spring of 1999
. Dick Wolf , along with officials from NBC and Studios USA were at the final auditions for the two leads at Rockefeller Center .
</item 2>

<item 3>
Law & Order: Special Victims Unit
It is the current longest running scripted non-animated U.S. primetime TV series since the cancellation of the original Law & Order on May 24 , 2010 and is the
fourth - longest running scripted U.S. primetime TV series on a major broadcast network . Law & Order : Special Victims Unit originally centered almost
exclusively on the detectives of the Special Victims Unit in a fictional version of the 16th Precinct of the New York City Police Department . As the series
progressed , additional supporting characters were added as allies of the detectives in the New York County Manhattan District Attorney 's office ( known as
advisers from the Sex Crimes Bureau ) and the Medical Examiner 's office . Certain episodes will go into detail about detectives ' personal lives and how they
may or may not tie into the crimes dealt with during the show . Typical episodes follow the detectives and their colleagues as they investigate and prosecute
sexually based offenses , child abuse , and crimes against the elderly . The show starred Christopher Meloni as Detective Elliot Stabler and Mariska Hargitay as
Detective Olivia Benson for its first twelve seasons until the former left the cast , unable to come to an agreement on his contract .
</item 3>

<item 4>
Law & Order: Special Victims Unit
Served Law & Order : Criminal Intent Law & Order : Legacies Related series Homicide : Life on the Street ( 1993 -- 1999 ) New York Undercover ( 1994 -- 1998 )
Arrest & Trial ( 2000 -- 2001 ) Deadline ( 2000 -- 2001 ) Crime & Punishment ( 2002 -- 2004 ) Conviction ( 2006 ) In Plain Sight ( 2008 -- 2012 ) Chicago
franchise Chicago Fire ( 2012 -- present ) Chicago P.D. ( 2014 -- present ) Chicago Med ( 2015 -- present ) Chicago Justice ( 2017 ) Films Exiled : A Law &
Order Movie ( 1998 ) Homicide : The Movie ( 2000 ) Law & Order : Special Victims Unit Characters Detectives Elliot Stabler Olivia Benson John Munch Monique
Jeffries Fin Tutuola Chester Lake Nick Amaro Amanda Rollins Dominick Carisi Jr .
</item 4>

<item 5>
Law & Order: Special Victims Unit
1999 ( 1999 - 09 - 20 ) -- present Chronology Related shows Law & Order franchise External links Website Law & Order : Special Victims Unit ( often abbreviated
to Law & Order : SVU or just SVU ) is an American police procedural , legal , crime drama television series set in New York City , where it is also primarily
produced . In the style of the original Law & Order , episodes are often `` ripped from the headlines '' or loosely based on real crimes that have received
media attention . Created by Dick Wolf , the series premiered on NBC on September 20 , 1999 , as the second series in Wolf 's successful Law & Order franchise .
Law & Order : Special Victims Unit has been nominated for and won numerous awards , including the 2006 Emmy for Outstanding Lead Actress in a Drama Series for
Mariska Hargitay , the first , and to date only , Emmy to be received by a regular on any Law & Order series . It is the current longest running scripted
non-animated U.S.
</item 5>

<item 6>
Law & Order: Special Victims Unit
Law & Order : Special Victims Unit - Wikipedia Law & Order : Special Victims Unit Jump to : navigation , search For the current season , see Law & Order :
Special Victims Unit ( season 19 ) . Law & Order : Special Victims Unit Also known as Law & Order : SVU SVU Genre Police procedural Legal drama Thriller Created
by Dick Wolf Starring Christopher Meloni Mariska Hargitay Richard Belzer Dann Florek Michelle Hurd Stephanie March Ice - T B.D. Wong Diane Neal Tamara Tunie
Adam Beach Michaela McManus Danny Pino Kelli Giddish Raúl Esparza Peter Scanavino Opening theme Theme of Law & Order : Special Victims Unit Composer ( s ) Mike
Post Country of origin United States Original language ( s ) English No. of seasons 19 No. of episodes 421 ( list of episodes ) Production Executive producer (
s ) Dick Wolf Robert Palm ( season 1 ) David J.
</item 6>

<item 7>
Law & Order: Special Victims Unit
On May 12 , 2017 , the series was renewed for a nineteenth season , which premiered on September 27 , 2017 . As of January 17 , 2018 , Law & Order : Special
Victims Unit has aired 421 original episodes . Contents ( hide ) 1 Production 1.1 History and development 1.1. 1 Executive producers 1.2 Filming 1.3 Broadcast
history 1.4 Russian adaptation 2 Casting 2.1 Salaries 3 Cast and characters 4 Series overview 5 Episodes 6 Reception 6.1 U.S. television ratings 6.2 Awards and
honors 7 Broadcast and streaming 7.1 Syndication 8 International broadcast 9 References 9.1 Notes 9.2 Bibliography 10 External links Production ( edit ) History
and development ( edit ) The idea for Law & Order : Special . Victims Unit originated with the 1986 `` preppie murder '' case of Robert Chambers , who strangled
Jennifer Levin , a woman he dated whom he later killed during what he claimed was consensual `` rough sex '' in Manhattan 's Central Park .
</item 7>

<item 8>
Law & Order: Special Victims Unit
Cast and characters ( edit ) Main article : List of Law & Order : Special Victims Unit characters Cast Character Rank / Position Seasons Notes Regular Recurring
Guest Christopher Meloni Elliot Stabler Detective 1 -- 12 Mariska Hargitay Olivia Benson Lieutenant 1 -- Richard Belzer John Munch DA Investigator 1 -- 15 15 ,
17 Dann Florek Donald Cragen Captain 1 -- 15 16 Michelle Hurd Monique Jeffries Detective 1 -- 2 Stephanie March Alexandra Cabot Assistant District Attorney 2 --
5 , 11 2 , 10 , 13 6 Ice - T Odafin `` Fin '' Tutuola Detective 2 -- Tamara Tunie Melinda Warner Medical Examiner 7 -- 12 2 -- 6 , 13 -- 17 19 B.D.
</item 8>

<item 9>
Law & Order: Special Victims Unit
The series follows a unit of investigators in Moscow whose job is to investigate crimes of a sexual nature . The series airs on NTV and is produced by Pavel
Korchagin , Felix Kleiman , and Edward Verzbovski and directed by Dmitry Brusnikin . The screenplays are written by Sergei Kuznvetsov , Elena Karavaeshnikova ,
and Maya Shapovalova . Casting ( edit ) Cast of Law & Order : Special Victims Unit Cast of seasons 4 -- 5 ( 2002 -- 04 ) , from left : Ice - T , Richard Belzer
, Mariska Hargitay , Dann Florek , Christopher Meloni , B.D.
</item 9>

<item 10>
Law & Order: Special Victims Unit
External links ( edit ) Wikimedia Commons has media related to Law & Order : Special Victims Unit . Wikiquote has quotations related to : Law & Order : Special
Victims Unit Official website on NBC Law & Order : Special Victims Unit on IMDb Law & Order : Special Victims Unit at TV.com `` List of Law & Order : SVU
Episodes '' . TV Guide . Law & Order : Special Victims Unit on MyNetworkTV Law & Order franchise Series Law & Order ( 1990 -- 2010 ) Law & Order : Special
Victims Unit ( 1999 -- present ) Law & Order : Criminal Intent ( 2001 -- 2011 ) Law & Order : Trial by Jury ( 2005 -- 2006 ) Law & Order : LA ( 2010 -- 2011 )
Law & Order True Crime ( 2017 -- present ) Adaptations Paris enquêtes criminelles ( 2007 -- 2008 ) Law & Order : UK ( 2009 -- 2014 ) Video games Law & Order :
Dead on the Money Law & Order : Double or Nothing Law & Order : Justice Is Served Law & Order : Criminal Intent Law & Order : Legacies Related series Homicide :
</item 10>

<item 11>
*Law & Order: Special Victims Unit* (SVU) is a New York City police procedural and legal crime drama created by Dick Wolf. Premiering on NBC on September 20,
1999, it became the second series in the *Law & Order* franchise. Episodes often draw on real crimes. Mariska Hargitay won a 2006 Emmy for Outstanding Lead
Actress in a Drama Series.
</item 11>

<item 12>
Law & Order: Special Victims Unit
Talk of the Nation . NPR . Retrieved December 14 , 2009 . Jump up ^ Writer : Michael R. Perry . Director : Constantine Makris ( February 11 , 2000 ) . ``
Limitations '' . Law & Order : Special Victims Unit . Season 1 . Episode 14 . NBC . Jump up ^ Writers : Jeff Eckerle & David J. Burke . Director : Ted Kotcheff
( October 20 , 2000 ) . `` Wrong is Right '' . Law & Order : Special Victims Unit . Season 2 . Episode 1 . NBC . Jump up ^ Brooks , Tim ; Marsh , Earle ( 2007 )
. The Complete Directory to Prime Time Network and Cable TV Shows 1946 - Present ( Ninth Edition ) . Ballantine Books . p. 1695 - 1698 . ISBN 978 - 0 - 345 -
49773 - 4 .
</item 12>

<item 13>
Law & Order: Special Victims Unit
2017 ( 2017 - 09 - 27 ) TBA TBA TBA Reception ( edit ) U.S. television Ratings ( edit ) Law & Order : Special Victims Unit premiered on Monday , September 20 ,
1999 . After nine episodes , the show was moved to Friday nights , where it found its audience and following its first and second seasons became a Top 20 -
overall show , overcoming the `` Friday night death slot '' phenomenon . Beginning with the season five , the show aired on Tuesdays to compete with CBS '
Judging Amy and ABC 's NYPD Blue . In its later years , Law & Order : Special Victims Unit consistently outperformed Law & Order in the Nielsen ratings for
first run episodes until the latter 's cancellation in 2010 . In 2016 , a New York Times study of the 50 TV shows with the most Facebook Likes found that SVU 's
popularity was `` atypical : generally slightly more popular in rural areas and the Black Belt , but largely restricted to the eastern half of the country . It
's most popular in Albany , N.Y. ; least in Colorado and Utah '' .
</item 13>

<item 14>
*Law & Order: Special Victims Unit* follows elite NYPD detectives based at Manhattan’s 16th Precinct as they investigate sexual offenses—including rape, child
abuse, and domestic violence—and other cases involving vulnerable victims. Working with the Manhattan District Attorney’s office, they pursue justice while
coping with the investigations’ effects on their lives. Stories often draw on real crimes and address social and political issues. Early central partners were
Elliot Stabler and Olivia Benson, joined by John Munch and Brian Cassidy, with
</item 14>

<item 15>
Law & Order: Special Victims Unit
Characters Kim Burgess Antonio Dawson Erin Lindsay Hank Voight Episodes Season 1 5 Chicago Med Characters Episodes Season 1 Other Chicago Justice See also Law &
Order franchise Law & Order : Special Victims Unit Crossovers `` Comic Perversion '' `` Chicago Crossover '' NBC programming ( current and upcoming ) Primetime
American Ninja Warrior ( since 2011 ) America 's Got Talent ( since 2006 ) Better Late Than Never ( since 2016 ) The Blacklist ( since 2013 ) Blindspot ( since
2015 ) The Brave ( since 2017 ) Chicago Fire ( since 2012 ) Chicago Med ( since 2015 ) Chicago P.D. ( since 2014 ) Dateline NBC ( since 1992 ) Ellen 's Game of
Games ( since 2017 ) First Dates ( since 2017 ) The Good Place ( since 2016 ) Great News ( since 2017 ) Hollywood Game Night ( since 2013 ) Law & Order :
Special Victims Unit ( since 1999 ) Law & Order True Crime ( since 2017 ) Little Big Shots ( since 2016 ) Marlon ( since 2017 ) Midnight ,
</item 15>

<item 16>
*Law & Order: Special Victims Unit* is a New York City-set television spin-off created by Dick Wolf and produced by Wolf Films. It is filmed in New York,
features multiple main characters, is based on actual events, and has audio description.
</item 16>

<item 17>
Law & Order: Special Victims Unit
Wong George Huang FBI Special Agent 4 -- 12 2 -- 3 13 -- 15 , 17 Diane Neal Casey Novak Senior Assistant District Attorney 5 -- 9 13 12 Adam Beach Chester Lake
Detective 9 8 Michaela McManus Kim Greylek Assistant District Attorney 10 Danny Pino Nick Amaro Detective 13 -- 16 Kelli Giddish Amanda Rollins Detective 13 --
Raúl Esparza Rafael Barba Assistant District Attorney 15 -- 14 Peter Scanavino Dominick Carisi Jr .
</item 17>

<item 18>
Created by Dick Wolf, *Law & Order: Special Victims Unit* is an NBC police and legal drama that premiered September 20, 1999. Set in Manhattan’s fictional 16th
Precinct, it follows detectives and prosecutors handling sex crimes, child abuse, and other vulnerable-victim cases, often inspired by real events. Mariska
Hargitay won a 2006 Emmy. The series became a ratings hit despite an early Friday slot, later shifting among weeknights. Fil
</item 18>

<item 19>
Law & Order: Special Victims Unit
The unit also works with the Manhattan District Attorney 's office as they prosecute cases and seek justice for SVU 's victims and survivors with precision and
a passion to win and bring closure to the intense investigations . The series often uses stories that are `` ripped from the headlines '' or based on real
crimes . Such episodes take a real crime and fictionalize it by changing some details . Originally the show focused around the detective pairings of Elliot
Stabler & Olivia Benson and John Munch & Brian Cassidy . Stabler is a seasoned veteran of the unit who has seen it all and tries his best to protect his family
from the horrors he sees every day . His partner Benson 's difficult past as the child of a rape victim is the reason she joined the unit . Backing them up is
John Munch , and his first partner Brian Cassidy . Munch is a transfer from Baltimore 's homicide unit , who brings his acerbic wit , conspiracy theories , and
street - honed investigative skills . Whilst Cassidy is young and eager to learn from his fellow detectives . These two detective teams received support from
Detectives Monique Jeffries and Ken Briscoe .
</item 19>

<item 20>
Law & Order: Special Victims Unit
Series overview ( edit ) In the criminal justice system , sexually based offenses are considered especially heinous . In New York City , the dedicated
detectives who investigate these vicious felonies are members of an elite squad known as the Special Victims Unit . These are their stories . -- Opening
narration spoken by Steven Zirnkilton Based out of the New York City Police Department 's 16th precinct in Manhattan , Law & Order : Special Victims Unit delves
into the dark side of the New York underworld as the detectives of a new elite force , the Special Victims Unit ( SVU for short ) , investigate and prosecute
various sexually - oriented crimes including rape , pedophilia , and domestic violence . They also investigate the abuses of children , the disabled and elderly
victims of non-sexual crimes who require specialist handling . All the while trying to balance the effects of the investigation on their own lives . Its stories
also touch on the political and societal issues associated with gender identity , sexual preferences , and equality rights . While the victim is often murdered
, this is not always the case , and victims frequently play prominent roles in episodes .
</item 20>
=== END ITEM id=45949b5c1faf78e0 ===

=== ITEM id=9dcd47cf65f25353 ===
Gold sentences and facts:
Sentence 0: Ronkonkoma is a major railroad station and transportation hub along the Main Line of the Long Island Rail Road in Ronkonkoma, New York.
  Fact 0.0: Ronkonkoma is a major railroad station.
  Fact 0.1: Ronkonkoma is a major transportation hub.
  Fact 0.2: Ronkonkoma is along the Main Line of the Long Island Rail Road.
  Fact 0.3: The Ronkonkoma railroad station is in Ronkonkoma, New York.
Sentence 1: Ronkonkoma ( ) is a hamlet and census-designated place (CDP) on Long Island in the Town of Islip, New York, United States.
  Fact 1.0: Ronkonkoma is a hamlet.
  Fact 1.1: Ronkonkoma is a census-designated place (CDP).
  Fact 1.2: Ronkonkoma is on Long Island.
  Fact 1.3: Ronkonkoma is in the Town of Islip.
  Fact 1.4: The Town of Islip is in New York, United States.

Retrieved items:
<item 1>
Grand Central Parkway
The Grand Central Parkway (GCP) is a 14.61-mile (23.51 km) long parkway that stretches from the Triborough Bridge in New York City to Nassau County on Long
Island.

 At the Queens–Nassau border, it becomes the Northern State Parkway, which runs across the northern part of Long Island through Nassau County and into Suffolk
County, where it ends in Hauppauge.

 The westernmost stretch (from the Triborough Bridge to exit 4) also carries a short stretch of Interstate 278 (I-278).

 The parkway runs through Queens and passes the Cross Island Parkway, Long Island Expressway, LaGuardia Airport and Citi Field, home of the New York Mets.

 The parkway is designated New York State Route 907M (NY 907M), an unsigned reference route.

 Despite its name, the Grand Central Parkway was not named after Grand Central Terminal.
</item 1>

<item 2>
Lacona Railroad Station and Depot
Lacona Railroad Station and Depot, also known as New York Central and Hudson River Railroad Station and Depot, is a historic railway depot located at Lacona in
Oswego County, New York.

 It was built in 1891 by the New York Central and Hudson River Railroad.

 It is a small rectangular, one story, gable ended structure.
</item 2>

<item 3>
Ronkonkoma, New York
Ronkonkoma ( ) is a hamlet and census-designated place (CDP) on Long Island in the Town of Islip, New York, United States.

 The population of the CDP was 19,082 at the 2010 census.
</item 3>

<item 4>
Old Country Road
Old Country Road is a major east–west thoroughfare through central Nassau County and extending into western Suffolk County on Long Island, New York.

 It serves many of the major shopping centers in central Nassau County including Roosevelt Field Mall.

 The road also forms part of the border between the towns of Hempstead and North Hempstead.

 In Nassau County, Old Country Road is county-maintained as the unsigned County Route 25 (CR 25) west of Round Swamp Road.
</item 4>

<item 5>
Hyde Park Railroad Station
The Hyde Park Railroad Station is the former New York Central Railroad station located where Crum Elbow Creek flows into the Hudson River in Hyde Park, New
York.

 A one-story wooden station was first established by the Central at the spot in 1851 by the Hudson River Railroad, connecting New York City and Albany.

 It was replaced by the existing building, built in a combination of the Mission and Spanish Revival styles by Warren and Wetmore, the railroad's preferred
architects who had also designed Grand Central Terminal and the nearby Poughkeepsie station, in 1914.
</item 5>

<item 6>
New Rochelle Harbor (Long Island Sound)
New Rochelle Harbor is the name of a harbor located along Long Island Sound in the city of New Rochelle in Westchester County, New York.

 The Davenport Neck peninsula off the mainland divides New Rochelle's waterfront into two bays; the westerly referred to as New Rochelle Harbor and the easterly
as Echo Bay.
</item 6>

<item 7>
Jamestown Gateway Train Station
The Jamestown Gateway Train Station, also known as the Jamestown Erie Railroad station, and the Erie-Lackawanna Railroad Station, is a historic train station
located at Jamestown in Chautauqua County, New York.

 Although no longer an active railroad station due to a lack of passenger service in the area after a restoration done in 2011 the building currently serves as
a bus transportation center and community space for Jamestown.

 The first train arrived at Jamestown on August 25, 1860 as part of the Atlantic and Great Western Railroad.
</item 7>

<item 8>
Great Neck, New York
Great Neck is a region on Long Island, New York, that covers a peninsula on the North Shore of Long Island, which includes the villages of Great Neck, Great
Neck Estates, Great Neck Plaza, and others, as well as an area south of the peninsula near Lake Success and the border territory of Queens.

 The incorporated village of Great Neck had a population of 9,989 at the 2010 census, while the larger Great Neck area comprises a residential community of some
40,000 people in nine villages and hamlets in the town of North Hempstead, of which Great Neck is the northwestern quadrant.

 Great Neck has five ZIP Codes (11020–11024), and one school district.
</item 8>

<item 9>
Westchester Avenue (NYW&amp;B station)
Westchester Avenue is a former railroad station located in the borough of the Bronx in New York City, partially suspended over Amtrak's busy Northeast Corridor
line.

 It was built in 1908 with rich terra cotta detailing to a design by Cass Gilbert, who would later employ similar terra cotta detailing in his 1910 design for
the Woolworth Building.

 Train service to the station ceased in 1937, and as of 2014 the station was a ruin in poor condition.
</item 9>

<item 10>
North Creek Railroad Station
The North Creek Railroad Station is a historic railroad station complex located at North Creek, Warren County, New York.

 The complex consists of the railroad station, the freight house, round house, turntable, and horse barn.

 The station was built in 1874 and is a simple, rectangular, gable roofed building with a broad, overhanging strut-supported roof in the Stick-Eastlake style.

 Its exterior is covered with vertical boards.
</item 10>

<item 11>
Rynella, Louisiana
Rynella is an unincorporated community in Iberia Parish, Louisiana, that consists of a few residential dwellings and a volunteer fire department along Highway
329 (also known as the Avery Island Highway).

 The name "Rynella" allegedly is an acronym deriving from the last two letters of the first names of three local women, Rosema"RY", Pauli"NE", and Lei"LA"
McIlhenny (someone eventually adding an extra L to the resulting word).

 They were daughters of Edward Avery McIlhenny, a noted Louisiana conservationist who presided over McIlhenny Company, maker of Tabasco brand pepper sauce at
nearby Avery Island.

 (At one time McIlhenny operated a general store at Rynella and he owned much of the land that now comprises and surrounds the community.)
</item 11>

<item 12>
New York State Route 108
New York State Route 108 (NY 108) is a 1.72 mi north–south state highway located on the Suffolk County side of the Suffolk–Nassau county line on Long Island,
New York, in the United States.

 It is a spur route connecting NY 25A in Cold Spring Harbor to the Cold Spring Harbor station on the Long Island Rail Road's Port Jefferson Branch via Harbor
Road.

 Harbor Road terminates at an intersection with Woodbury Road, on the Nassau County line, which carries County Route 11 to the east and unsigned County Route 12
to the west.

 NY 108, assigned in the early 1930s, is the shortest state highway on Long Island.
</item 12>

<item 13>
Long Island Electric Railway
The Long Island Electric Railway was a streetcar company operating in Brooklyn, Queens, and Nassau County, New York, United States between 1894 and 1926.

 The company was partially owned by the Long Island Consolidated Electric Companies, a holding company for the Long Island Rail Road and partially by August
Belmont and the Interborough Rapid Transit Company.

 It connected the east end of the Fulton Street El at Crescent Street station in City Line, Brooklyn with Jamaica, Queens, and ran from there to the Nassau
County line at Queens Village and to Far Rockaway, Queens via Nassau County.

 It also had a connection to Belmont Park.

 The New York and Long Island Traction Company used trackage rights over its line from Crescent Street to Queens Village.
</item 13>

<item 14>
Outer barrier
The outer barrier, also known as the Long Island and New York City barrier islands, refers to the string of barrier islands that divide the lagoons south of
Long Island, New York from the Atlantic Ocean.

 These islands include Coney Island, Long Beach Barrier Island, Island Park, Jones Beach Island, Fire Island and Westhampton Island.

 The outer barrier extends 75 mi along the South Shore of Long Island, from Rockaway Beach on the New York City/Nassau County border from Long Beach Barrier
Islands' western edge, to Suffolk County's east end of Shinnecock Bay.
</item 14>

<item 15>
Ridgefield Park station
Ridgefield Park Station, also known as West Shore Station, was railroad station in Ridgefield Park, New Jersey at the foot of Mount Vernon Street served by the
New York, Susquehanna and Western Railroad (NYSW) and the West Shore Railroad, a division of New York Central (NYCRR) The New York, Ontario and Western Railway
(NYO&W) had running rights along the West Shore and sometimes stopped at Ridgefield Park.

 First opened in 1883 it was one of three passenger stations in the village, the others being the Little Ferry Station to the south and Westview Station to the
north.

 The station house, built at a cost $100,000 opened in 1927.

 Southbound service crossed Overpeck Creek and continued to terminals on the Hudson River waterfront where there was connecting ferry service across the Hudson
River to Manhattan.

 Northbound near Bogota the parallel NYSW and West Shore lines diverge and continue into northern New Jersey, Pennsylviania, and upstate New York.

 Passenger service ended in 1966.
</item 15>

<item 16>
Miracle Mile (Manhasset)
The Miracle Mile is a prominent shopping district in Manhasset on the North Shore of Long Island in Nassau County, New York.

 The area along Northern Boulevard is well known for its high-end premium open-air shopping center, the Americana Manhasset.
</item 16>

<item 17>
Ronkonkoma (LIRR station)
Ronkonkoma is a major railroad station and transportation hub along the Main Line of the Long Island Rail Road in Ronkonkoma, New York.

 The station is the eastern terminus of the Ronkonkoma Branch and the western terminus of the out Branch.
</item 17>

<item 18>
Erie Railroad Depot (Rochester, New York)
Erie Railroad Depot, Erie Railroad Station or Erie Depot was the terminal station for the Erie Railroad in Rochester, New York, designed by George E. Archer,
the railroad's architect.

 The station opened in 1887 between the Genesee River and Exchange Street on the south side of Court St. The station was one of the Erie's few electrified
railroad stations, and was one of the first stations to provide electric commuter services in 1907.

 In 1905 the Lehigh Valley Railroad Station opened directly across the Genesee River from the Erie Depot.
</item 18>

<item 19>
Lake Worth station
Lake Worth is a Tri-Rail commuter rail station in Lake Worth, Florida, at the confluence of Lake Worth Road (SR 802) and Interstate 95.

 Opening to service January 9, 1989, parking is available at this station, all of which is beneath I-95 on the south side of Lake Worth Road.
</item 19>

<item 20>
Riverton, New York
Riverton, New York was a planned community built in 1973 in the town of Henrietta, New York, along the Genesee River.

 Riverton was seventh of the thirteen communities receiving Federal guarantee assistance from HUD as part of their New Communities Program created by the Urban
Growth and New Community Development Act of 1970.

 $12 million was earmarked for the community.

 Riverton was supposed to encompass a 2335 acre land area bordered on the north by the New York State Thruway, on the west by the Genesee River, on the east by
East River Rd., and on the south by the Rush-Henrietta town line, with some development continuing east along Erie Station Rd.

 Original plans called for construction to occur for a 16-year period and eventually house over 25,000 people, with the community including an 18-hole golf
course, 12 swimming pools, 3 artificial lakes, a marina on the Genesee, and commercial and industrial centers.

 However, only a small portion of this was built along Scottsville-West Henrietta Rd.
</item 20>
=== END ITEM id=9dcd47cf65f25353 ===
