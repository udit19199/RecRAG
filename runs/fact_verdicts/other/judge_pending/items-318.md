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

=== ITEM id=4e75b9c454712aa2 ===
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
Leeds band Vib Gyor took its name from rainbow colors ordered by wavelength. Its debut single “Fallen” (July 2006) gained acclaim and radio play. The Secret EP
(March 2007), recorded in Bath by Paul Corkett, includes a hidden instrumental; The White EP followed in November, recorded at Rockfield by Ken Thomas. Leeds
alternative-rock band Distortion Mirrors formed in 2011. Other releases include Edward Sharpe and the Magnetic Zeros’ 201
</item 1>

<item 2>
Edward Sharpe and the Magnetic Zeros
Edward Sharpe and the Magnetic Zeros is an American folk rock band formed in Los Angeles, California in 2007.

 The group is led by lead singer Alex Ebert.

 The band's name is based on a story Ebert wrote in his youth, about a messianic figure named Edward Sharpe.

 Drawing from roots rock, folk, gospel, and psychedelic music, the band's image and sound evoke the hippie movement of the 1960s and 1970s.

 The group's first show was played July 18, 2007 at The Troubadour in West Hollywood, California.

 Their first studio album, "Up from Below", was released on July 7, 2009 on Community Records and featured the popular single "Home".

 The group released their second full-length album, "Here", on May 29, 2012, and third album, "Edward Sharpe and the Magnetic Zeros", on July 23, 2013.

 Their fourth studio album, "PersonA", was released in April 2016.
</item 2>

<item 3>
Mazzy Star
Mazzy Star is an American alternative rock band formed in Santa Monica, California, in 1989 from the group Opal, a collaboration of guitarist David Roback and
bassist Kendra Smith.

 Roback's friend Hope Sandoval became the group's vocalist when Smith left the band.
</item 3>

<item 4>
Orpheo McCord
Orpheo McCord (born 1979) is an American drummer and percussionist.

 He is an original member of Edward Sharpe and the Magnetic Zeros, and a former member of The Fall, Fool's Gold and Cass McCombs.
</item 4>

<item 5>
Lingdian
Zero Band () are a Chinese rock band from Inner Mongolia.

 The lead singer is Zhou Xiaoou (周晓鸥).

 The English name "Zero Band" was used in Beijing concert advertisements, though the band did not originally use an English name; the name has also been
translated as "Point Zero" in some older English publications.

 The band appeared on the Jingwen label in China, but were licensed outside China by JVC.

 One of the top Beijing bands at the end of the 1990s, Lingdian originally suffered the same resistance from government-owned venues as other indigenous PRC
rock bands.
</item 5>

<item 6>
Bullmoose
Bullmoose (aka Zach Dobbins) is a Canadian rock band formed in Elgin, Ontario in 1996.

 Three of the original members continue in the band, which today is based in Montreal.

 They include twin brothers Jeff Cowan (drums/vocals) and Seamus Cowan (bass/vocals) from Westport, Ontario and Eric Lawrance (guitar/vocals) from Delta,
Ontario, who launched the band when they attended school at Montreal.

 The band performs in the rock music genre, citing experimental influences of the late 1960s and early 1970s.
</item 6>

<item 7>
The Shins
The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.

 The band's current lineup consists of James Mercer (vocals, guitar, songwriter), Jon Sortland (drums), Mark Watrous (guitar), Casey Foubert (guitar), Yuuki
Matthews (bass), and Patti King (keyboards).

 The band is based in Portland, Oregon.
</item 7>

<item 8>
Vector (band)
Vector was a rock band formed in Sacramento, California in the early 1980s by Jimmy Abegg, Steve Griffith and Charlie Peacock.

 The band had several drummers over the years, including Aaron Smith and Bruce Spencer, both of whom also played drums for The 77s.
</item 8>

<item 9>
The White Stripes
The White Stripes were an American rock duo formed in 1997 in Detroit, Michigan.

 The group consisted of Jack White (songwriter, vocals, guitar, piano, and mandolin) and Meg White (drums and vocals).

 After releasing several singles and three albums within the Detroit music scene, The White Stripes rose to prominence in 2002, as part of the garage rock
revival scene.

 Their successful and critically acclaimed albums "White Blood Cells" and "Elephant" drew attention from a large variety of media outlets in the United States
and the United Kingdom, with the single "Seven Nation Army" and its guitar line becoming their signature song.

 The band recorded two more albums, "Get Behind Me Satan" in 2005 and "Icky Thump" in 2007, and dissolved in 2011 after a lengthy hiatus from performing and
recording.
</item 9>

<item 10>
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
</item 10>

<item 11>
Manimal Vinyl
Manimal Vinyl is a Calabasas based record label founded in 2006 by experimental musician and fashion stylist, Paul Beahan.

 They were originally known as a psychedelic folk label that makes semi-annual tribute records for worldwide charities, having eventually switched to dance
music and progressive underground.

 They are the label who has release debut records from act ranging from Warpaint to Bat for Lashes and exclusive singles from Moby, Duran Duran, Carla Bruni,
Edward Sharpe and the Magnetic Zeros.

 In 2008, they founded the annual Manimal Festival in Pioneertown, California which ran from 2008-2010.

 The festival has featured line-ups with Edward Sharpe and the Magnetic Zeros, Warpaint, Ariel Pink and papercranes.

 Manimal has offices in Los Angeles and New York City.
</item 11>

<item 12>
Louis XIV (band)
Louis XIV is an American rock band from San Diego, California.

 The band has released four EPs between 2003 and 2007, and three albums between 2003 and 2008, the latter two of which were distributed by Atlantic Records.

 The band broke up in 2009, but in 2013, in an interview with The Reno Dispatch, Jason Hill confirmed that the band had decided to reunite.
</item 12>

<item 13>
Profiles cover rock and metal acts, musicians, albums, and songs. Candlelight Red’s “Demons” and *Reclamation* were produced by Sevendust’s Morgan Rose; Louis
XIV reunited after a 2009 breakup. Mazzy Star’s sparse “Into Dust” features acoustic guitar and violin. Other highlights include Assembly of Dust’s Reid
Genauer, American Hi-Fi’s pop-punk mix, Mastodon’s *Leviathan*, Pantera’s shift to groove metal, and
</item 13>

<item 14>
Of Montreal
of Montreal is an American experimental pop band from Athens, Georgia.

 It was founded by frontman Kevin Barnes in 1996, named after a failed romance between Barnes and a woman "of Montreal."

 The band is identified as part of the Elephant 6 collective.

 Throughout its existence, of Montreal's musical style has evolved considerably and drawn inspiration from numerous 1960s psychedelic pop acts.
</item 14>

<item 15>
PersonA
PersonA (pronounced "Persona") is the fourth studio album by the band Edward Sharpe and the Magnetic Zeros.

 It was released on April 15, 2016.
</item 15>

<item 16>
Edward Sharpe and the Magnetic Zeros (album)
Edward Sharpe and the Magnetic Zeros is the third album by Edward Sharpe and the Magnetic Zeros.

 It was released on July 23, 2013 in North America and was released on July 29, 2013 around the world through Vagrant Records, Rough Trade Records and Communion
Records.

 Frontman Alex Ebert stated that "These songs mean everything to me - It's the rawest, most liberated, most rambunctious stuff we've done."
</item 16>

<item 17>
Beasts of Bourbon
Beasts of Bourbon are an Australian alternative rock, blues rock band formed in August 1983, with James Baker on drums (ex-Hoodoo Gurus), Spencer P. Jones on
guitar (The Johnnys), Tex Perkins on vocals (Dum Dums), Kim Salmon on guitar and Boris Sujdovic on bass guitar (both ex-The Scientists).

 Except for mainstays, Jones and Perkins, the line-up has changed as the group splintered and reformed several times.

 Their debut album, "The Axeman's Jazz" (July 1984), was the best selling Australian alternative rock album for 1984.

 Their debut single, "Psycho", is a cover version of the Leon Payne original, and was the best selling Australian alternative rock single for that year.

 However the group disbanded by mid-1985 and each member pursued other musical projects.

 They reformed in 1987 and issued a second album, "Sour Mash", in December 1988 on Red Eye Records.

 According to rock music historian, Ian McFarlane, it "virtually redefined the parameters of guitar-based rock'n'roll.
</item 17>

<item 18>
The collection surveys music albums, artists, songs, and genres across rock, pop, metal, and electronic music. Highlights include Patty Griffin’s 2004 album
*Impossible Dream*; Edward Sharpe and the Magnetic Zeros’ 2013 album and 2010 single; the White Stripes’ rise, breakup, acclaimed *Elephant* (2003), and
Grammy-winning “Seven Nation Army”; and biographies of Meg White and Jack White. Other entries cover releases by Steve Winwood
</item 18>

<item 19>
Alexander (Alex Ebert album)
Alexander is the first solo album by American musician Alex Ebert, lead singer of Edward Sharpe and the Magnetic Zeros and Ima Robot.

 It was released on March 1, 2011 under the Community Records label.

 The song "Truth" was featured in the season 4 premiere of AMC's "Breaking Bad" titled "Box Cutter".
</item 19>

<item 20>
Here Comes Louis Smith
Here Comes Louis Smith is the debut album by American trumpeter Louis Smith recorded in 1958 and released on the Blue Note label.

 Originally recorded for the Transition label, the company went out of business shortly afterwards and before the recording could be released.

 The album masters were acquired by Blue Note's Alfred Lion.
</item 20>
=== END ITEM id=4e75b9c454712aa2 ===

=== ITEM id=01d10383434a446a ===
Gold sentences and facts:
Sentence 0: Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.
  Fact 0.0: Warrel Dane was born on March 7, 1969.
  Fact 0.1: Warrel Dane is the lead singer of the band Sanctuary.
  Fact 0.2: Sanctuary is an American power metal band.
Sentence 1: Roy Sætre Khantatat (born March 12, 1970), is a Norwegian singer-songwriter.
  Fact 1.0: Roy Sætre Khantatat was born on March 12, 1970.
  Fact 1.1: Roy Sætre Khantatat is a Norwegian singer-songwriter.

Retrieved items:
<item 1>
Dan Ouellette
Dan Ouellette is an American artist, illustrator, director, author and production designer.

 He began drawing as a child inspired by Escher, Dalí and Moebius.

 His drawings usually begin with very rough sketches and are intended to capture a moment of tension or eroticism.

 His art pushes his audience into areas where people feel less than comfortable, stating that the "US which is so puritanical, our bodies are usually a great
source of anxiety and fear".

 As a production designer, he has designed over fifteen independent feature films in the past decade as well as numerous commercials and music videos.

 He is best known as the director for the music videos "Blue" and "Looking Glass" by The Birthday Massacre, receiving over 4 million combined views on YouTube,
and has directed music videos for the industrial band Android Lust.

 He has done production design for many films over the years including "Chasing Sleep" starring Jeff Daniels.

 Dan's artwork is strongly themed around surrealism and mostly done in pencil.

 As an artist he has exhibited widely.

 He has been published in numerous anthology art books including "Bio-Mannerism" which also features work by H.R.
</item 1>

<item 2>
Sanctuary (band)
Sanctuary is an American heavy metal band founded in Seattle in 1985.

 They split up in 1992, but reformed 18 years later.

 The band consists of Warrel Dane (vocals), Lenny Rutledge (guitar), Nick Cordle (guitar), George Hernandez (bass), and Dave Budbill (drums).

 To date, they have released four studio albums and one live EP.
</item 2>

<item 3>
Graph query row:
person: Roy Sætre Khantatat
birth_date: March 12, 1970
relationship: MEMBER_OF
related_entity: Kamelot
</item 3>

<item 4>
Peter Wichers
Peter Wichers is best known as one of the founding members of Swedish melodic death metal band, Soilwork.

 From 1995 until late 2005, when he announced his departure from the band, he was known as the lead guitarist and also a songwriter, especially on their
"Stabbing the Drama" album., He rejoined Soilwork in 2008 and played on 2010s The Panic Broadcast and in June 2012 he quit Soilwork for the second time.

 After leaving Soilwork, he filled in for Adam Dutkiewicz when he was injured on Killswitch Engage's European tour.

 More recently, he has collaborated with singers from across the melodic death metal genre including Anders Fridén, former band mate Björn "Speed" Strid and
John Bush (vocalist of Anthrax) to make a CD much in the same style as "Roadrunner United", entitled "Nuclear Blast All-Stars".

 He also co-wrote Warrel Dane's solo record "Praises to the War Machine".
</item 4>

<item 5>
Terry Kath
Terry Alan Kath (January 31, 1946 – January 23, 1978) was an American musician and songwriter, best known as the original guitarist, one of the lead singers and
founding members of the rock band Chicago.

 He has been praised by the band for his guitar skills and Ray Charles-influenced vocal style.
</item 5>

<item 6>
Nevermore (album)
Nevermore is the eponymous debut studio album by American heavy metal band Nevermore, released on February 14, 1995 by Century Media Records.

 It was singer Warrel Dane and bassist Jim Sheppard's first release after departing from their previous band, Sanctuary, in 1994.

 Having recruited drummer Van Williams and former Sanctuary touring guitarist Jeff Loomis, they formed the band Nevermore and began anew.
</item 6>

<item 7>
Doug Grean
Doug Grean is an American record producer, audio engineer, guitarist, based in Los Angeles.

 He has worked with artists Sheryl Crow, Ricki Lee Jones, Glen Campbell, Scott Weiland, Slash, Velvet Revolver, Stone Temple Pilots, The Crystal Method, Tim
McGraw, Cyndi Lauper, Annabella Lwin (Bow Wow Wow), Corey Glover (Living Color), Camp Freddy, DJ Hurricane and John Taylor (Duran Duran).

 Grean was formerly the lead guitarist and touring musical director for Scott Weiland and the Wildabouts.

 Some of Grean's television appearances with Weiland include: VH1 Legends, Last Call with Carson Daly, The Tonight Show with Jay Leno, and the Grammy awards
with Velvet Revolver as keyboardist, performing "All Across the Universe" with Stevie Wonder, Norah Jones, Bono, Steven Tyler, Brian Wilson, and Alison Krauss.
</item 7>

<item 8>
Nevermore
Nevermore is an American progressive metal band from Seattle, Washington, United States.

 Formed in 1991, they are known to incorporate elements from various styles such as power metal, modern hard rock, classic heavy metal and technical thrash
metal.

 The band has been on hiatus since 2011, due to personal issues between the band members.

 In April 2015, lead singer Warrel Dane confirmed that Nevermore has not disbanded, and there is a possibility for them to continue in the next two years with
another album.
</item 8>

<item 9>
John Warhola
John Warhola (May 31, 1925 – December 24, 2010) played a pivotal role in maintaining the legacy of his younger brother, pop artist Andy Warhol, assigned
responsibility by their father on his deathbed to ensure that Andy attended college and serving as a trustee of the Andy Warhol Foundation for the Visual Arts
after his brother's death in 1987.

 Warhola oversaw the establishment of The Andy Warhol Museum in Pittsburgh and the Andy Warhol Museum of Modern Art in Medzilaborce, Slovakia.
</item 9>

<item 10>
Dan Regan
Dan Regan is a former trombone player for the Southern California-based ska punk band Reel Big Fish.

 He joined the band in 1994 and retired in October 2013.

 Regan has also played trombone in The Littlest Man Band with Scott Klopfenstein (formerly of Reel Big Fish) and currently has a hip-hop side project under the
alias Black Casper.

 He was the second longest lasting member of Reel Big Fish from 1994 until October 2013.

 He currently is starting a brewery in Long Beach, California.
</item 10>

<item 11>
Richard Hawley
Richard Willis Hawley (born 17 January 1967) is an English guitarist, singer-songwriter and producer.

 After his first band Treebound Story (formed while he was still at school) broke up, Hawley found success as a member of Britpop band Longpigs in the 1990s.

 After that group broke up in 2000, he later joined the band Pulp, led by his friend Jarvis Cocker, for a short time.

 As a solo musician, Hawley has released seven studio albums.

 He has been nominated for a Mercury prize twice and once for a Brit Award.

 He has collaborated with Lisa Marie Presley, Arctic Monkeys, Manic Street Preachers and Paul Weller.
</item 11>

<item 12>
Praises to the War Machine
Praises to the War Machine is the debut and only solo release/album by heavy metal vocalist Warrel Dane from Nevermore, released on April 25, 2008.

 The album was produced by Peter Wichers, who was tapped by Dane to work on the album while Wichers was still a member of Soilwork.

 After leaving that band in 2007, Wichers co-wrote the album with Dane and played on eight of its tracks.

 Soilwork drummer Dirk Verbeuren and former Himsa guitarist Matt Wicklund also played on the album.

 Nevermore guitarist Jeff Loomis and the band's touring guitarist at the time Chris Broderick make guest appearances, along with James Murphy, who had performed
on the Nevermore album "This Godless Endeavor".

 "Praises to the War Machine" includes two cover songs, The Sisters of Mercy's "Lucretia My Reflection" and "Patterns" by Paul Simon.

 Dane had previously covered a Simon song on Nevermore's album "Dead Heart in a Dead World".
</item 12>

<item 13>
Warrel Dane
Warrel Dane (born March 7, 1969) is the lead singer of the American power metal band Sanctuary.

 He is also known as the former lead singer of currently inactive progressive metal band Nevermore.

 He is a natural baritone, though he was known for his high-pitched vocals with Serpent's Knight and on the first two Sanctuary albums.

 Later in his career, Dane became more notable for his distinctively deep, dramatic voice.
</item 13>

<item 14>
Graph query row:
person: Warrel Dane
birth_date: March 7, 1969
relationship: MEMBER_OF
related_entity: Nevermore
</item 14>

<item 15>
The Year of the Voyager
The Year Of The Voyager is a double DVD/CD released by Nevermore.

 It was released in Europe on October 20, 2008 and in North America on November 25, 2008 via Century Media.

 The set covers the "This Godless Endeavor" touring cycle, starting with live footage from the U.S. Gigantour 2005, the Metal Mania festival 2006 in Poland, the
Wacken Open Air festival in 2006 in Germany and the main DVD show recorded at the Zeche in Bochum, Germany.

 Bonus material includes two songs from Century Media USA 10th Anniversary Party 2001, all promo videos and an interview with singer Warrel Dane which was
recorded at the Roax Film Studios in Berlin in the spring of 2008.
</item 15>

<item 16>
Gaahl
Kristian Eivind Espedal (born 7 August 1975), better known by his stage name Gaahl, is a Norwegian vocalist and artist.

 He is best known as the former frontman of Norwegian black metal band Gorgoroth.

 He is also the founder and frontman of Trelldom and Gaahlskagg.

 Since leaving Gorgoroth he has been involved with God Seed, Wardruna, and Gaahls Wyrd.

 He was the focus of the documentary "True Norwegian Black Metal" and also appeared in the film "Flukt".
</item 16>

<item 17>
Jason White (musician)
Jason White (born November 11, 1973) is an American musician, best known as the current touring guitarist for the American punk rock band Green Day.

 He has played as a touring member of Green Day since 1999.

 However, in 2012, he was promoted to being an official member of the band before demoting himself back to his touring guitarist role in 2016.

 He is also the guitarist/vocalist for the Californian punk band Pinhead Gunpowder, lead guitarist/lead vocalist for California, and co-founder of Adeline
Records alongside Billie Joe Armstrong.
</item 17>

<item 18>
Scott Weiland
Scott Richard Weiland ( ; born Scott Richard Kline; October 27, 1967 – December 3, 2015) was an American musician, singer and songwriter.

 During a career spanning three decades, Weiland was best known as the lead singer of the band Stone Temple Pilots from 1989 to 2002 and 2008 to 2013.

 He was also a member of supergroup Velvet Revolver from 2003 to 2008 and recorded one album with another supergroup, Art of Anarchy.

 He established himself as a solo artist as well, releasing three studio albums, two cover albums, and collaborations with several other musicians throughout
his career.
</item 18>

<item 19>
Cody B. Ware
Cody Morgan Verdecias (born September 4,1988), better known by his stage name Cody B. Ware is an American Rapper, Songwriter and A&R from Queens, New York who
works on hip-hop and black metal.

 He is a member of the Queens-Based music collective World's Fair.

 Verdecias is a child of interracial parents and he is of half-Afro-Rican and half-Jewish descent.

 According to Verdecias, Bad Rabbits "blessed" him with the stage name Cody B. Ware after Retired Pro Wrestler Koko B. Ware.

 Verdecias says that growing up, his musical influences in hip-hop were Nas, Andre 3000, Big Pun, Khujo Goodie of Goodie Mob and he was also inspired by rock
artists such as Daryl Palumbo of Glassjaw and Jacob Bannon of Converge.
</item 19>

<item 20>
Roy Khan
Roy Sætre Khantatat (born March 12, 1970), is a Norwegian singer-songwriter.

 Commonly known as Roy Khan or simply Khan, he was the lead vocalist for the symphonic power metal band Kamelot from 1997 to his departure in 2011.

 He co-wrote most of Kamelot's songs with the band's guitarist and founder Thomas Youngblood during his tenure.

 Prior to joining Kamelot, Khan was lead singer for the Norwegian progressive metal band Conception from 1991 until 1997 when they disbanded.
</item 20>
=== END ITEM id=01d10383434a446a ===

=== ITEM id=ba6516154587e927 ===
Gold sentences and facts:
Sentence 0: In the middle of 1984 a Brazilian company called Prológica, which made its own versions of 8 bits US computers, brought to the Brazilian market a new equipment for its personal computer series called "CP" (shorten of Personal Computer in Portuguese).
  Fact 0.0: In the middle of 1984, a Brazilian company called Prológica brought a new equipment to the Brazilian market
  Fact 0.1: Prológica made its own versions of 8 bits US computers
  Fact 0.2: The new equipment was for Prológica's personal computer series
  Fact 0.3: The new equipment was called "CP"
  Fact 0.4: CP is short for Personal Computer in Portuguese
Sentence 1: The Atari ST is a line of home computers from Atari Corporation and the successor to the Atari 8-bit family.
  Fact 1.0: The Atari ST is a line of home computers from Atari Corporation
  Fact 1.1: The Atari ST is the successor to the Atari 8-bit family
Sentence 2:  The Atari ST is the first personal computer to come with a bitmapped color GUI, using a version of Digital Research's GEM released in February 1985.
  Fact 2.0: The Atari ST is the first personal computer to come with a bitmapped color GUI
  Fact 2.1: The Atari ST's bitmapped color GUI uses a version of Digital Research's GEM
  Fact 2.2: The version of Digital Research's GEM used by the Atari ST was released in February 1985

Retrieved items:
<item 1>
Computer Magazine
Computer Magazine (and their website www.ComputerMagazine.com) is a popular magazine and online news site on computing and technology, offering current news and
reviews of popular and new business and consumer technologies, software, hardware, mobile computing, tablets, PCs, Macs, Windows, Linux, telecom, cellular,
wireless, data, cloud and science news on digital technologies and everything in the "tech-sphere and digi-verse", especially focused on information technology,
devices, software and services and related subjects, such as networking, servers, data centers and corporate data infrastructure technologies, and the Internet.

 Their online site, since 1997, is located at ComputerMagazine.com.

 "Computer Magazine" produces industry instructional and a popular ongoing webcast/podcast talk show and performs evaluations and reviews of IT industry
technology products, hardware, software and services with objective reporting widely respected as independent and objective, and trusted in the industry.
</item 1>

<item 2>
Optimus S.A.
Optimus S.A. was a Polish company specializing in assembly of PCs, fiscal systems, and providing complex IT solutions for companies.In the 1990s Optimus was one
of the leaders of the Polish computer market.
</item 2>

<item 3>
Computer Press Association
Founded in 1983, the Computer Press Association (CPA) was established to promote excellence in the field of computer journalism.

 The association was composed of working editors, writers, producers, and freelancers who covered issues related to computers and technology.

 The CPA conducted the annual Computer Press Awards, which was the preeminent editorial awards of the computer and technology media.

 The CPA Awards honored outstanding examples in print, broadcast and electronic media.

 Awards were given for print publications, such as PC Magazine; online news media, such as Newsbytes News Network (both were multiple winners); individual
columns and features by well-known journalists such as Steven Levy (author of “”); broadcast awards such as “Best Radio Program”; as well as book awards in
categories such as Best Product Specific Book.

 CPA President Jeff Yablon (1994-1996) developed an updated code of ethics for technology journalists that was adopted by many major trade show groups, most
notably Bruno Blenheim.

 The Computer Press Association disbanded in 2000.
</item 3>

<item 4>
ATASCII
The ATASCII character set, from ATARI Standard Code for Information Interchange", alternatively ATARI ASCII", is the variation on ASCII used in the Atari 8-bit
family of home computers.

 The first of this family were the Atari 400 and 800, released in 1979, and later models were released throughout the 1980s.

 The last computer to use the ATASCII character set was the Atari XEGS which was released in 1987.

 The Atari ST family of computers used the different Atari ST character set.
</item 4>

<item 5>
ST/Amiga Format
ST Amiga Format was a computer magazine that covered the Atari ST and Amiga computers.

 It was published by Future plc to cover the ever growing market for the, then-new, 16-bit home computers.

 Issues were equally balanced with coverage for both Commodore Amiga and Atari ST systems.

 Issue 1 included a main feature 'ST or Amiga?

 The Choice is Yours', where the pros and cons for each machine was examined.
</item 5>

<item 6>
Happy drives
Happy drives are series of disk drive enhancements for the Atari 8-bit and Atari ST computer families produced by a small company Happy Computers.

 Happy Computers is most noted for the add-in boards for the Atari 810 and Atari 1050 disk drives, which achieved a tremendous speed improvement for reading and
writing, and for the ability to "back up" floppies.

 Happy's products were among the most popular Atari computer add-ons.

 They were still in use and active in the aftermarket as of 2009.
</item 6>

<item 7>
V3 Gaming PC
V3 Gaming PC is a manufacturer of custom-built personal computers headquartered in Lomita, California.

 The company, founded in 2010 by industry veterans, touts compatibility with 3D gaming technologies such as NVIDIA 3D Vision as a selling point for its
products.

 V3 Gaming PC computers are specifically designed for the gaming and enthusiast markets, and offer different levels of performance for different usage
environments and price segments.

 V3 offers several different models of desktop computers ranging from full-tower systems to small form factor mini-PCs, all of which are liquid-cooled.

 The company also has a range of laptop computers with high-end gaming hardware and full HD displays.

 In the company's review guide, sent to technology publications along with computer samples, they state that they are developing several component-level
products, though none appear to be available at this time.
</item 7>

<item 8>
Atari Corporation
Atari Corporation was an American manufacturer of computers and video game consoles from 1984 to 1996.

 Atari Corp. was founded in July 1984 when Warner Communications sold the home computing and game console divisions of Atari, Inc. to Jack Tramiel.

 Its chief products were the Atari ST, , Atari 7800, Atari Lynx, and Atari Jaguar.

 The company reverse merged with JTS Inc. in 1996, becoming a small division, which itself closed when JTS liquidated the IP to Hasbro Interactive in 1998.
</item 8>

<item 9>
Atari Corporation, formed in 1984 after Jack Tramiel bought Atari’s computer and console divisions, made systems including the ST, 7800, Lynx, and Jaguar before
merging with JTS in 1996; Hasbro acquired its IP in 1998. Atari-related computing included Megamax C, a fast ST compiler; TOS/GEM and efforts toward
multitasking successors; Happy disk-drive upgrades; ATASCII for 8-bit computers; and the ST, an early
</item 9>

<item 10>
Computer Magazine
"Computer Magazine" is a free publication (in addition to their webcasts and other resources) sponsored by the nonprofit UTCP (United Technology and Computing
Professionals) organization, and as such charges no fees for the publication nor is influenced by advertising, so their reviews are relied on in the industry
and considered unbiased and thorough.

 "Computer Magazine" is one of the early large technology publications and resources available on the web still existent and thriving today and that has
remained independent.

 ComputerMagazine.com is a tech news and resources consolidator that publishes part of the site in a semi-time line/blogging format that is popular among their
wide following of subscriber and non-subscriber readers, allowing readers to respond and comment on various articles.

 Site contributors include many of the well known technology authors, experts and publication sources, content and articles are provided by major technology
syndicators and by external expert technology sources (such as "Computer World", "Information Week", "Network World", "Wired," "Time", etc.)
</item 10>

<item 11>
DTACK Grounded
DTACK Grounded was a computer hobbyist newsletter published from July 1981 to September 1985 by Hal W. Hardenberg.

 Subtitled "The Journal of Simple 68000 Systems", the newsletter was dedicated to the proposition that the Motorola 68000 CPU could be used to build simple fast
computers.

 In 1981 this was a revolutionary idea.

 This was before 68000-based personal computers like the Apple Macintosh, Commodore Amiga, and Atari ST had been created.

 In 1981 Motorola was marketing the 68000 solely as a CPU for high-end Unix workstations.

 Hal believed that the 68000 could be used as a simple embedded microprocessor as well, and used the newsletter to explain how to do that.
</item 11>

<item 12>
Page 6
Page 6 (subtitled "Atari Users Magazine", and later known as New Atari User) was an independent British publication aimed at users of Atari home computers.

 It was published between 1982 and 1998.

 The computer magazine supported both the Atari 8-bit family of computers (400/800/XL/XE) and the Atari ST range.
</item 12>

<item 13>
XaAES
FreeMint, MultiTOS, and a few more obscure OSes are all successors to TOS the proprietary operating system of the Atari ST computer.

 Later models of the ST Computer were called the TT and the Falcon.

 TOS stands for The Operating System or Tramiel Operating System, as Jack Tramiel was the owner of Atari.

 GEMDOS itself was a near clone of DOS, the IBM PC OS.

 This was most visible to users in the 8.3 character file naming system.

 Like all personal computer operating systems of the day, TOS was single tasking.

 GEM, the graphical user interface, was licensed from Digital Research and was not included in Apple's lawsuit against DR, thus the Macintosh like appearance
and ways of doing things remained on Atari computers.

 As time went on, the big goal for the ST within and without Atari was to have a multitasking TOS.
</item 13>

<item 14>
Megamax C
Megamax C is a K&R implementation of C for the Atari ST, Apple IIgs, and Macintosh computers.

 Sold by Megamax, Inc., based in Richardson, Texas, the package includes a one-pass compiler, linker, editor, resource construction kit, and documentation.

 In the early days of the Atari ST, Megamax C was the primary competitor to the Alcyon C compiler from Digital Research which was included in the official
developer kit from Atari.

 According to a review in "Antic" magazine, Megamax C compiled a small benchmark program six times faster than Digital Research's compiler.
</item 14>

<item 15>
NEC SX-6
The SX-6 is a supercomputer built by NEC Corporation that debuted in 2001; the SX-6 was sold under license by Cray Inc. in the U.S. Each SX-6 single-node system
contains up to eight vector processors, which share up to 64 GB of computer memory.

 The SX-6 processor is a single chip implementation containing a vector processor unit and a scalar processor fabricated in a 0.15 μm CMOS process with copper
interconnects, whereas the SX-5 was a multi-chip implementation.
</item 15>

<item 16>
PC Magazine
PC Magazine (shortened as PCMag) is an American computer magazine published by Ziff Davis.

 A print edition was published from 1982 to January 2009.

 Publication of online editions started in late 1994 and continues to this day.
</item 16>

<item 17>
Volvo 440/460
The Volvo 440 and 460 are versions of a small family car produced by the Swedish manufacturer Volvo between 1987 and 1996.

 The 440 was introduced in 1987, whilst the 460 followed in 1989.

 They were built at the NedCar factory in Born, The Netherlands.

 The 440 was a five door front wheel drive hatchback and the 460 a saloon.

 They shared many components with the already successful Volvo 480, including floorpan, front and rear suspension, engines, transmission and braking systems.
</item 17>

<item 18>
Atari ST
The Atari ST is a line of home computers from Atari Corporation and the successor to the Atari 8-bit family.

 The initial ST model, the 520ST, saw limited release in April-June 1985 and was widely available in July.

 The Atari ST is the first personal computer to come with a bitmapped color GUI, using a version of Digital Research's GEM released in February 1985.

 The 1040ST, released in 1986, is the first personal computer to ship with a megabyte of RAM in the base configuration and also the first with a
cost-per-kilobyte of less than US$1.
</item 18>

<item 19>
Prológica CP-400
In the middle of 1984 a Brazilian company called Prológica, which made its own versions of 8 bits US computers, brought to the Brazilian market a new equipment
for its personal computer series called "CP" (shorten of Personal Computer in Portuguese).
</item 19>

<item 20>
Compilers: Principles, Techniques, and Tools
Compilers: Principles, Techniques, and Tools is a computer science textbook by Alfred V. Aho, Monica S. Lam, Ravi Sethi, and Jeffrey D. Ullman about compiler
construction.

 First published in 1986, it is widely regarded as the classic definitive compiler technology text.
</item 20>
=== END ITEM id=ba6516154587e927 ===

=== ITEM id=b64a5d5dc128ffc7 ===
Gold sentences and facts:
Sentence 0: We admitted we were powerless over alcohol -- that our lives had become unmanageable . Came to believe that a Power greater than ourselves could restore us to sanity . Made a decision to turn our will and our lives over to the care of God as we understood Him . Made a searching and fearless moral inventory of ourselves . Admitted to God , to ourselves , and to another human being the exact nature of our wrongs . Were entirely ready to have God remove all these defects of character . Humbly asked Him to remove our shortcomings . Made a list of all persons we had harmed , and became willing to make amends to them all . Made direct amends to such people wherever possible , except when to do so would injure them or others . Continued to take personal inventory , and when we were wrong , promptly admitted it . Sought through prayer and meditation to improve our conscious contact with God as we understood Him , praying only for knowledge of His will for us and the power to carry that out . Having had a spiritual awakening as the result of these steps , we tried to carry this message to alcoholics , and to practice these principles in all our affairs .
  Fact 0.0: We admitted we were powerless over alcohol.
  Fact 0.1: We admitted our lives had become unmanageable.
  Fact 0.2: We came to believe that a Power greater than ourselves could restore us to sanity.
  Fact 0.3: We made a decision to turn our will and our lives over to the care of God as we understood Him.
  Fact 0.4: We made a searching and fearless moral inventory of ourselves.
  Fact 0.5: We admitted to God, to ourselves, and to another human being the exact nature of our wrongs.
  Fact 0.6: We were entirely ready to have God remove all these defects of character.
  Fact 0.7: We humbly asked God to remove our shortcomings.
  Fact 0.8: We made a list of all persons we had harmed.
  Fact 0.9: We became willing to make amends to all persons we had harmed.
  Fact 0.10: We made direct amends to such people wherever possible, except when to do so would injure them or others.
  Fact 0.11: We continued to take personal inventory.
  Fact 0.12: When we were wrong, we promptly admitted it.
  Fact 0.13: We sought through prayer and meditation to improve our conscious contact with God as we understood Him.
  Fact 0.14: We prayed only for knowledge of God's will for us.
  Fact 0.15: We prayed only for the power to carry out God's will for us.
  Fact 0.16: Having had a spiritual awakening as the result of these steps, we tried to carry this message to alcoholics.
  Fact 0.17: We tried to practice these principles in all our affairs.
Sentence 1: We admitted we were powerless over alcohol -- that our lives had become unmanageable .
  Fact 1.0: We admitted we were powerless over alcohol.
  Fact 1.1: We admitted our lives had become unmanageable.

Retrieved items:
<item 1>
Twelve-step program
As AA chapters were increasing in number during the 1930s and 1940s , the guiding principles were gradually defined as the Twelve Traditions . A singleness of
purpose emerged as Tradition Five : `` Each group has but one primary purpose -- to carry its message to the alcoholic who still suffers '' . Consequently ,
drug addicts who do not suffer from the specifics of alcoholism involved in AA hoping for recovery technically are not welcome in `` closed '' meetings unless
they have a desire to stop drinking alcohol . The principles of AA have been used to form many numbers of other fellowships specifically designed for those
recovering from various pathologies ; each emphasizes recovery from the specific malady which brought the sufferer into the fellowship . Twelve steps ( edit )
For more details on this topic , see List of Twelve Step alternate wordings . The following are the original twelve steps as published by Alcoholics Anonymous :
We admitted we were powerless over alcohol -- that our lives had become unmanageable . Came to believe that a Power greater than ourselves could restore us to
sanity . Made a decision to turn our will and our lives over to the care of God as we understood Him .
</item 1>

<item 2>
Twelve-step program
Retrieved September 28 , 2012 . Jump up ^ Bill W. ( April 1946 ) . `` Our A.A. Experience Has Taught Us That : '' . The A.A. Grapevine . Alcoholics Anonymous .
2 ( 11 ) . ISSN 0362 - 2584 . OCLC 50379271 . ^ Jump up to : Kurtz LF , Chambon A ( 1987 ) . `` Comparison of self - help groups for mental health '' . Health &
Social Work . 12 ( 4 ) : 275 -- 83 . PMID 3679015 . ^ Jump up to : Ronel , Natti ( 2000 ) . `` From Self - Help to Professional Care : An Enhanced Application
of the 12 - Step Program '' . The Journal of Applied Behavioral Science . 36 ( 1 ) : 108 -- 122 . doi : 10.1177 / 0021886300361006 . ISSN 1552 - 6879 . OCLC
1783135 .
</item 2>

<item 3>
Twelve-step program
Jump up ^ Saulnier , Christine Flynn ( 1996 ) . `` Images of the Twelve - Step Model , and Sex and Love Addiction in an Alcohol Intervention Group for Black
Women '' . Journal of Drug Issues . 26 ( 1 ) : 95 -- 123 . doi : 10.1177 / 002204269602600107 . Jump up ^ Brandsma , Jeffrey M. ; Dicarli , M ( 1976 ) . ``
Toward a More Rational Alcoholics Anonymous '' . Rational Living . 11 ( 1 ) : 35 -- 37 . doi : 10.1016 / j. nuclcard. 2007.06. 118 . ISSN 0034 - 0049 . OCLC
1763461 . PMID 17826317 . ^ Jump up to : Levine , Betsy ; Kellen , Bonnie ( 2000 ) . `` Chapter 18 : Debtors Anonymous and Psychotherapy '' . In Benson , April
Lane . I shop , therefore I am : compulsive buying and search for shelf . pp. 431 -- 454 .
</item 3>

<item 4>
Twelve-step program
AA , as such , ought never be organized ; but we may create service boards or committees directly responsible to those they serve . Alcoholics Anonymous has no
opinion on outside issues ; hence the AA name ought never be drawn into public controversy . Our public relations policy is based on attraction rather than
promotion ; we need always to maintain personal anonymity at the level of press , radio , and films . Anonymity is the spiritual foundation of all our
traditions , ever reminding us to place principles before personalities . Process ( edit ) In the twelve - step program human structure is symbolically
represented in three dimensions : physical , mental , and spiritual . The problems the groups deal with are understood to manifest themselves in each dimension
. For addicts and alcoholics the physical dimension is best described by the allergy - like bodily reaction resulting in the compulsion to continue using
substances after the initial use . The statement in the First Step that the individual is `` powerless '' over the substance - abuse related behavior at issue
refers to the lack of control over this compulsion , which persists despite any negative consequences that may be endured as a result .
</item 4>

<item 5>
Twelve-step program
Made a searching and fearless moral inventory of ourselves . Admitted to God , to ourselves , and to another human being the exact nature of our wrongs . Were
entirely ready to have God remove all these defects of character . Humbly asked Him to remove our shortcomings . Made a list of all persons we had harmed , and
became willing to make amends to them all . Made direct amends to such people wherever possible , except when to do so would injure them or others . Continued
to take personal inventory , and when we were wrong , promptly admitted it . Sought through prayer and meditation to improve our conscious contact with God as
we understood Him , praying only for knowledge of His will for us and the power to carry that out . Having had a spiritual awakening as the result of these
steps , we tried to carry this message to alcoholics , and to practice these principles in all our affairs . In some cases , where other twelve - step groups
have adapted the AA steps as guiding principles , step one is uniquely different for each organization , these are sometimes altered to emphasize principles
important to those particular fellowships , or to remove gender - biased language .
</item 5>

<item 6>
Twelve-step programs describe addiction’s mental obsession as recurring thoughts that lead people to resume compulsive behavior, often despite knowing they may
lose control. The First Step’s “unmanageability” reflects this lack of choice. The underlying spiritual malady is self-centeredness; working the steps aims to
replace it with moral awareness, self-sacrifice, and constructive, unselfish action. This gradual “spiritual awakening” differs from temporary, dramatic
abreaction. Members emphasize admitting their problem.
</item 6>

<item 7>
Twelve-step program
Contents ( hide ) 1 Overview 2 History 3 Twelve Steps 4 Twelve Traditions 5 Process 6 Sponsorship 7 Effectiveness 8 Criticism 8.1 Confidentiality 8.2 Cultural
identity 9 See also 10 References 11 Further reading 11.1 Scholarly publications Overview ( edit ) Twelve - step methods have been adapted to address a wide
range of alcoholism , substance - abuse and dependency problems . Over 200 self - help organizations -- often known as fellowships -- with a worldwide
membership of millions -- now employ twelve - step principles for recovery . Narcotics Anonymous was formed by addicts who did not relate to the specifics of
alcohol dependency . Demographic preferences related to the addicts ' drug of choice has led to the creation of Cocaine Anonymous , Crystal Meth Anonymous and
Marijuana Anonymous . Behavioral issues such as compulsion for , and / or addiction to , gambling , crime , food , sex , hoarding , debting and work are
addressed in fellowships such as Gamblers Anonymous , Overeaters Anonymous , Sexaholics Anonymous and Debtors Anonymous .
</item 7>

<item 8>
Twelve-step programs originated with Alcoholics Anonymous, founded in 1935, and have since spread to hundreds of fellowships addressing addiction and other
problems. Their steps emphasize powerlessness, a Higher Power, self-examination, amends, ongoing accountability, and helping others; traditions guide
autonomous, nonprofessional groups. Members often work with sponsors. Research and criticism report mixed outcomes, and findings may not generalize across
programs. Group confidentiality is customary, not legally protected.
</item 8>

<item 9>
Twelve-step program
It is in this spirit that members often identify themselves along with an admission of their problem , often as `` Hi , I 'm ( first name only ) , and I 'm an
alcoholic '' . Sponsorship ( edit ) A sponsor is a more experienced person in recovery who guides the less - experienced aspirant ( `` sponsee '' ) through the
program 's twelve steps . New members in twelve - step programs are encouraged to secure a relationship with at least one sponsor who both has a sponsor and has
taken the twelves steps themselves . Publications from twelve - step fellowships emphasize that sponsorship is a `` one on one '' nonhierarchical relationship
of shared experiences focused on working the Twelve Steps . According to Narcotics Anonymous : Sponsors share their experience , strength , and hope with their
sponsees ... A sponsor 's role is not that of a legal adviser , a banker , a parent , a marriage counselor , or a social worker . Nor is a sponsor a therapist
offering some sort of professional advice . A sponsor is simply another addict in recovery who is willing to share his or her journey through the Twelve Steps .
Sponsors and sponsees participate in activities that lead to spiritual growth .
</item 9>

<item 10>
Twelve-step program
The mental obsession is described as the cognitive processes that causes the individual to repeat the compulsive behavior after some period of abstinence ,
either knowing that the result will be an inability to stop or operating under the delusion that the result will be different . The description in the First
Step of the life of the alcoholic or addict as `` unmanageable '' refers to the lack of choice that the mind of the addict or alcoholic affords concerning
whether to drink or use again . The illness of the spiritual dimension , or `` spiritual malady , '' is considered in all twelve - step groups to be self -
centeredness . The process of working the steps is intended to replace self - centeredness with a growing moral consciousness and a willingness for self -
sacrifice and unselfish constructive action . In twelve - step groups , this is known as a spiritual awakening or religious experience . This should not be
confused with abreaction , which produces dramatic , but ephemeral , changes . In twelve - step fellowships , `` spiritual awakening '' is believed to develop ,
most frequently , slowly over a period of time . In accordance with the First Step , twelve - step groups emphasize self - admission by members of the problem
they are recovering from .
</item 10>

<item 11>
Twelve-step program
Twelve - step program - wikipedia Twelve - step program Jump to : navigation , search A twelve - step program is a set of guiding principles outlining a course
of action for recovery from addiction , compulsion , or other behavioral problems . Originally proposed by Alcoholics Anonymous ( AA ) as a method of recovery
from alcoholism , the Twelve Steps were first published in the 1939 book Alcoholics Anonymous : The Story of How More Than One Hundred Men Have Recovered from
Alcoholism . The method was adapted and became the foundation of other twelve - step programs . As summarized by the American Psychological Association , the
process involves the following : admitting that one can not control one 's alcoholism , addiction or compulsion ; recognizing a higher power that can give
strength ; examining past errors with the help of a sponsor ( experienced member ) ; making amends for these errors ; learning to live a new life with a new
code of behavior ; helping others who suffer from the same alcoholism , addictions or compulsions .
</item 11>

<item 12>
Twelve-step program
. Van Nuys , CA : Narcotics Anonymous World Service Office . ISBN 0 - 912075 - 02 - 3 . OCLC 14377415 . Jump up ^ Crnkovic , A. Elaine ; DelCampo , Robert L. (
March 1998 ) . `` A Systems Approach to the Treatment of Chemical Addiction '' . Contemporary Family Therapy . Springer Science + Business Media . 20 ( 1 ) : 25
-- 36 . doi : 10.1023 / A : 1025084516633 . ISSN 1573 - 3335 . Jump up ^ Hartigan , Francis ( 2001 ) . Bill W. : A Biography of Alcoholics Anonymous Cofounder
Bill Wilson . pp. 161 -- 162 . ISBN 0 - 312 - 28391 - 1 . OCLC 42772358 . Jump up ^ http://www.barefootsworld.net/aatraditions-gv1946.html ^ Jump up to : `` The
Twelve Traditions '' . The A.A. Grapevine . Alcoholics Anonymous .
</item 12>

<item 13>
Twelve-step program
The majority of twelve - step programs , however , address illnesses other than substance addiction . For example , the third - largest twelve - step program ,
Al - Anon , assists family members and friends of people who have alcoholism and other addictions . About twenty percent of twelve - step programs are for
substance addiction recovery , the other eighty percent address a variety of problems from debt to depression . It would be an error to assume the effectiveness
of twelve - step methods at treating problems in one domain translates to all or to another domain , therefore readers are directed to relevant sections in each
group 's article . Criticism ( edit ) See also : Alcoholics Anonymous : Criticism , Gamblers Anonymous § Criticism , Narcotics Anonymous § Controversies ,
Gamblers Anonymous : Criticism , Narcotics Anonymous : Controversies , and Overeaters Anonymous : Criticism The criticisms of twelve - step groups are as varied
as the pathologies they address . People have attended twelve - step meetings , only to find success eluded them . Their varied success rate and the belief in a
Higher Power suggested in them , are common criticisms of their universal applicability and efficacy .
</item 13>

<item 14>
Twelve-step program
ISSN 1552 - 6879 . OCLC 1783135 . Jump up ^ Alcoholics Anonymous ( 2001 - 06 - 01 ) . `` Chapter 2 : There Is a Solution '' . Alcoholics Anonymous ( PDF ) ( 4th
ed . ) . Alcoholics Anonymous World Services . p. 21 . ISBN 1893007162 . OCLC 32014950 . At some stage of his drinking career , he begins to lose all control of
his liquor consumption , once he starts to drink . Jump up ^ Alcoholics Anonymous ( 2001 - 06 - 01 ) . `` Chapter 2 : There Is a Solution '' . Alcoholics
Anonymous ( PDF ) ( 4th ed . ) . Alcoholics Anonymous World Services . p. 21 . ISBN 1893007162 . OCLC 32014950 . These observations would be academic and
pointless if ( he ) never took the first drink , thereby setting the terrible cycle in motion .
</item 14>

<item 15>
Twelve-step programs are recovery frameworks originating with Alcoholics Anonymous, whose steps were published in 1939 and later adapted by other groups. They
guide participants to acknowledge loss of control, seek strength from a higher power, examine past conduct with support from a sponsor, admit wrongs, make
amends, maintain personal accountability, and use prayer or meditation. The approach also emphasizes behavioral change and helping others; adapted programs may
revise steps to suit their fellowship.
</item 15>

<item 16>
Twelve-step program
`` Twelve - step recovery and community service '' . Health & Social Work . 28 ( 2 ) : 137 -- 145 . doi : 10.1093 / hsw / 28.2. 137 . CS1 maint : Multiple names
: authors list ( link ) Lile , B. ( 2003 ) . `` Twelve step programs : An update '' . Addictive Disorders & Their Treatment . 2 ( 1 ) : 19 -- 24 . Morgenstern ,
J. , Bux , D. , Labouvie , E. , Blanchard , K.A. , & Morgan , T.J. ( November 2002 ) . `` Examining mechanisms of action in 12 - step treatment : The role of 12
- step cognitions '' . Journal of Studies on Alcohol . 63 ( 6 ) : 665 -- 672 . PMID 12529066 . CS1 maint : Multiple names : authors list ( link ) Sheehan , T. (
2004 ) . `` Twelve Step Facilitation : A Necessary Treatment for Offenders '' .
</item 16>

<item 17>
Twelve-step program
. Alcoholics Anonymous World Services . ISBN 1 - 893007 - 16 - 2 . OCLC 32014950 . Jump up ^ `` World Service Board of Trustees Bulletin # 13 : Some thoughts
regarding our relationship to Alcoholics Anonymous '' . Narcotics Anonymous World Services . February 23 , 2007 . Archived from the original on October 6 , 2007
. Retrieved October 7 , 2007 . Jump up ^ `` NA History Chronology '' . January 13 , 2006 . Archived from the original on March 3 , 2009 . Retrieved October 7 ,
2007 . 1953 : ... this committee met regularly ... From the beginning ... 12 Steps ... 12 Traditions ... All Steps had ' We ' Jump up ^ `` The 12 Steps of
Recovery '' . Archived from the original on 2012 - 11 - 05 . Retrieved August 28 , 2010 . Jump up ^ `` The Twelve Steps of Marijuana Anonymous '' . Retrieved
September 28 , 2012 . Jump up ^ Bill W.
</item 17>

<item 18>
Twelve-step program
The A.A. Grapevine . Alcoholics Anonymous . 6 ( 6 ) . November 1949 . ISSN 0362 - 2584 . OCLC 50379271 . Jump up ^ Twelve Steps and Twelve Traditions . Hazelden
. February 2002 . ISBN 0 - 916856 - 01 - 1 . OCLC 13572433 . Jump up ^ `` For Anyone New Coming to A.A. ; For Anyone Referring People to A.A '' . Alcoholics
Anonymous World Services , Inc . Archived from the original on 2008 - 01 - 17 . Retrieved June 15 , 2006 . Jump up ^ Vaillant , George E. ( 2002 ) . ``
Singleness of Purpose '' ( PDF ) . About AA : A Newsletter for Professionals ( Fall / Winter ) . Jump up ^ Bill W. ( June 2001 ) . `` Chapter 5 : How It Works
'' . Alcoholics Anonymous ( PDF ) ( 4th ed . ) . Alcoholics Anonymous World Services .
</item 18>

<item 19>
Twelve-step program
137.4. 409 . PMID 6987904 . Jump up ^ Alcoholics Anonymous ( 1976 - 06 - 01 ) . `` Appendix II . Spiritual Experience '' . Alcoholics Anonymous . Alcoholics
Anonymous World Services . ISBN 0916856593 . OCLC 32014950 . Archived from the original on 2009 - 04 - 27 . Jump up ^ Hayes , Terrell ( February 2000 ) . ``
Stigmatizing Indebtedness : Implications for Labeling Theory '' . Symbolic Interaction. 23 ( 1 ) : 29 -- 46 . doi : 10.1525 / si. 2000.23. 1.29 . ^ Jump up to :
`` Sponsorship Q&A ( pamphlet ) '' ( PDF ) . New York : Alcoholics Anonymous World Services . Jump up ^ `` NYCMA : What is a Sponsor ? '' . New York Crystal
Meth Anonymous Intergroup . Archived from the original on 2016 - 04 - 04 . Retrieved October 8 , 2007 .
</item 19>

<item 20>
Twelve-step program
Confidentiality ( edit ) The Twelve Traditions encourage members to practice the spiritual principle of anonymity in the public media and members are also asked
to respect each others ' confidentiality . This is a group norm , however , and not legally mandated ; there are no legal consequences to discourage those
attending twelve - step groups from revealing information disclosed during meetings . Statutes on group therapy do not encompass those associations that lack a
professional therapist or clergyman to whom confidentiality and privilege might apply . Professionals and paraprofessionals who refer patients to these groups ,
to avoid both civil liability and licensure problems , have been advised that they should alert their patients that , at any time , their statements made in
meetings may be disclosed . Cultural identity ( edit ) One review warned of detrimental iatrogenic effects of twelve - step philosophy and labeled the
organizations as cults , while another review asserts that these programs bore little semblance to religious cults and that the techniques used appeared
beneficial to some . Another study found that a twelve - step program 's focus on self - admission of having a problem increases deviant stigma and strips
members of their previous cultural identity , replacing it with the deviant identity .
</item 20>
=== END ITEM id=b64a5d5dc128ffc7 ===
