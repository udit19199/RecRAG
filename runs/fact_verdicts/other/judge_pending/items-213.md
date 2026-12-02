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

=== ITEM id=2bc30dd7b21eb3a2 ===
Gold sentences and facts:
Sentence 0: Mastodon is an American heavy metal band from Atlanta, Georgia.
  Fact 0.0: Mastodon is an American heavy metal band.
  Fact 0.1: Mastodon is from Atlanta, Georgia.
Sentence 1:  Formed in 2000, the group is composed of bassist Troy Sanders, guitarists Brent Hinds and Bill Kelliher, and drummer Brann Dailor, all of whom perform vocals in studio (except Bill Kelliher).
  Fact 1.0: Mastodon was formed in 2000.
  Fact 1.1: Mastodon is composed of bassist Troy Sanders.
  Fact 1.2: Mastodon is composed of guitarist Brent Hinds.
  Fact 1.3: Mastodon is composed of guitarist Bill Kelliher.
  Fact 1.4: Mastodon is composed of drummer Brann Dailor.
  Fact 1.5: Troy Sanders, Brent Hinds, and Brann Dailor perform vocals in the studio.
  Fact 1.6: Bill Kelliher does not perform vocals in the studio.
Sentence 2:  Mastodon has released seven studio albums, as well as a number of other records.
  Fact 2.0: Mastodon has released seven studio albums.
  Fact 2.1: Mastodon has released a number of other records.
Sentence 3:  Mastodon's second full-length release, "Leviathan", is a concept album based on the novel "Moby-Dick" by Herman Melville.
  Fact 3.0: Mastodon's second full-length release is "Leviathan".
  Fact 3.1: "Leviathan" is a concept album.
  Fact 3.2: "Leviathan" is based on the novel "Moby-Dick".
  Fact 3.3: "Moby-Dick" was written by Herman Melville.
Sentence 4: Hole was an American alternative rock band that formed in Los Angeles, California in 1989 by singer and guitarist Courtney Love and lead guitarist Eric Erlandson.
  Fact 4.0: Hole was an American alternative rock band.
  Fact 4.1: Hole formed in Los Angeles, California in 1989.
  Fact 4.2: Hole was formed by singer and guitarist Courtney Love.
  Fact 4.3: Hole was formed by lead guitarist Eric Erlandson.

Retrieved items:
<item 1>
Team Hole in the Wall
Team Hole in the Wall is an athletic fundraising initiative managed by the Hole in the Wall Gang Camp.

 Amateur athletes join up to raise a specified amount of funds and receive entrance to a marathon, bike ride or other athletic event in support of seriously ill
children served by The Hole in the Wall Gang Camp or one of its associated camps around the world.

 Established in 2005, Team Hole in the Wall offers entrance into more than two dozen marathons and cycling events, including the New York City Marathon, Boston
Marathon and AngelRide cycling event in Connecticut.

 New Canaan resident and Newman's Own Vice President of Marketing Michael “Mike” Havard ran in the ING New York City Marathon prior to 2004, but in that year he
decided to use his participation to raise funds for The Hole in the Wall Gang Camp, raising nearly $40,000.

 The next year, he served as captain of the first Team Hole in the Wall team of 40 runners, raising $150,000.

 The number of Team Hole in the Wall members and events has risen each year since.

 In 2010, more than 1,800 Team Hole in the Wall members are expected to participate in 20 athletic events.
</item 1>

<item 2>
Mastodon (band)
Mastodon is an American heavy metal band from Atlanta, Georgia.

 Formed in 2000, the group is composed of bassist Troy Sanders, guitarists Brent Hinds and Bill Kelliher, and drummer Brann Dailor, all of whom perform vocals
in studio (except Bill Kelliher).

 They all perform vocals at live shows.

 Their musical style features progressive concepts and unique instrumentation.

 Mastodon has released seven studio albums, as well as a number of other records.

 The band's debut album, "Remission", released in 2002, garnered significant critical acclaim for its unique sound.

 Mastodon's second full-length release, "Leviathan", is a concept album based on the novel "Moby-Dick" by Herman Melville.

 Three magazines awarded the record "Album of the Year" in 2004: "Revolver", "Kerrang!

" and "Terrorizer".
</item 2>

<item 3>
Beasts of Bourbon
Beasts of Bourbon are an Australian alternative rock, blues rock band formed in August 1983, with James Baker on drums (ex-Hoodoo Gurus), Spencer P. Jones on
guitar (The Johnnys), Tex Perkins on vocals (Dum Dums), Kim Salmon on guitar and Boris Sujdovic on bass guitar (both ex-The Scientists).

 Except for mainstays, Jones and Perkins, the line-up has changed as the group splintered and reformed several times.

 Their debut album, "The Axeman's Jazz" (July 1984), was the best selling Australian alternative rock album for 1984.

 Their debut single, "Psycho", is a cover version of the Leon Payne original, and was the best selling Australian alternative rock single for that year.

 However the group disbanded by mid-1985 and each member pursued other musical projects.

 They reformed in 1987 and issued a second album, "Sour Mash", in December 1988 on Red Eye Records.

 According to rock music historian, Ian McFarlane, it "virtually redefined the parameters of guitar-based rock'n'roll.
</item 3>

<item 4>
Pantera
Pantera was an American heavy metal band from Arlington, Texas.

 The group was formed in 1981 by the Abbott brothers – drummer Vinnie Paul and guitarist Dimebag Darrell – along with lead vocalist Terry Glaze.

 Bassist Rex Brown joined the band the following year, replacing Tommy D. Bradford, who was the unofficial original.

 Having started as a glam metal band, Pantera released four albums during the 1980s.

 Looking for a new and heavier sound, Pantera replaced Glaze with Phil Anselmo in late 1986 and released "Power Metal" in 1988.

 With its fifth album, 1990's "Cowboys from Hell", Pantera introduced a groove metal sound.

 Pantera's sixth album, 1992's "Vulgar Display of Power", exhibited an even heavier sound. "

Far Beyond Driven" (1994) debuted at number one on the "Billboard" 200.
</item 4>

<item 5>
Blackdiamondskye
Blackdiamondskye was a 2010 North American concert tour by American bands Alice in Chains, Mastodon, and Deftones.

 Blackdiamondskye is a portmanteau of the three band's most recent albums: Alice in Chains' "Black Gives Way to Blue", Deftones' "Diamond Eyes", and Mastodon's
"Crack the Skye".

 The tour kicked off on September 16 in Chicago and culminated on October 16 in Paradise, Nevada.

 The tour lasted for 19 shows over the course of one month and featured shows at both outdoor amphitheatres and indoor venues.
</item 5>

<item 6>
Sanctuary (band)
Sanctuary is an American heavy metal band founded in Seattle in 1985.

 They split up in 1992, but reformed 18 years later.

 The band consists of Warrel Dane (vocals), Lenny Rutledge (guitar), Nick Cordle (guitar), George Hernandez (bass), and Dave Budbill (drums).

 To date, they have released four studio albums and one live EP.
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
Assembly of Dust
Assembly of Dust (also known as AOD) is an American rock band formed in 2002 by former Strangefolk frontman Reid Genauer.

 After the breakup of Strangefolk, Genauer decided to record a solo album, and he recruited some friends from Strangefolk's days on the road to help out.

 After titling the 2003 solo release “Assembly of Dust,” Genauer decided to use the name for his new group.

 AOD originally featured Genauer on lead vocals and guitar, Nate Wilson on the keyboard, Adam Terrell on lead guitar, John Leccese on bass, and Andy Herrick on
drums.

 In recent years the band has experienced some transformations, and the current status of the band now features Reid Genauer on lead vocals and guitar, Adam
Terrell on lead guitar, John Leccese on bass, Jason Crosby on the keys and violin, and Dave Diamond on the drums.

 Despite the changes in the band's lineup, AOD has managed to maintain the same high energy and tight musical finesse for which they are known.
</item 8>

<item 9>
The Studdogs
The Studdogs was a rock band from Orlando, Florida.

 The band's music contains elements of punk, blues rock, garage rock, and noise rock.

 The band was formed in 2000 and stayed active until 2005.

 They released a lot of material, particularly the full-length album, "The Gospel According to the Studdogs" and the 7" vinyl 3-song EP, and gained local and
national notoriety.

 They were featured in several national music magazines, including Magnet and Amplifier.

 Comparisons were made to the Stooges, Dead Boys, and it was said they sounded "like absolute victory by way of slurring, Rolling Stones-y garage rock from
nowhere in particular."

 Their drunken, abrasive live shows often ended with someone bleeding or being thrown out of the venue.

 Their live shows were said to be "what Howling Wolf would sound like through a wall of noise and distortion."
</item 9>

<item 10>
Nevermore
Nevermore is an American progressive metal band from Seattle, Washington, United States.

 Formed in 1991, they are known to incorporate elements from various styles such as power metal, modern hard rock, classic heavy metal and technical thrash
metal.

 The band has been on hiatus since 2011, due to personal issues between the band members.

 In April 2015, lead singer Warrel Dane confirmed that Nevermore has not disbanded, and there is a possibility for them to continue in the next two years with
another album.
</item 10>

<item 11>
Creed (band)
Creed is an American rock band formed in 1993 in Tallahassee, Florida.

 The band's best-known line-up consists of lead vocalist Scott Stapp, guitarist and vocalist Mark Tremonti, bassist Brian Marshall, and drummer Scott Phillips.

 Creed released two studio albums, "My Own Prison" in 1997 and "Human Clay" in 1999, before Marshall left the band in 2000.

 The band's third album, "Weathered", was released in 2001 with Tremonti handling bass before the band disbanded in 2004 due to increasing tension between
members.

 Tremonti, Marshall, and Phillips went on to found Alter Bridge while Stapp followed a solo career.
</item 11>

<item 12>
Bloodstained Endurance
Bloodstained Endurance is the sixth studio album by the Norwegian black/gothic metal band Trail of Tears.

 It was the first full-length album recorded after Kjetil Nordhus, Runar Hansen, Kjell Rune Hagen and Jonathan Perez left the band in November 2006, forcing
frontman Ronny Thorsen to assemble a new band.

 It is also the first album to feature soprano Cathrine Paulsen since "A New Dimension of Might" in 2002.

 The cover, by Travis Smith, uses the band logo from that album.
</item 12>

<item 13>
Hole (band)
Hole was an American alternative rock band that formed in Los Angeles, California in 1989 by singer and guitarist Courtney Love and lead guitarist Eric
Erlandson.

 The band had a revolving line-up of bassists and drummers, their most prolific being drummer Patty Schemel, and bassists Kristen Pfaff (d. 1994) and Melissa
Auf der Maur.
</item 13>

<item 14>
Meg White
Megan Martha "Meg" White (born December 10, 1974) is an American drummer and occasional singer known for her work with Jack White in the Detroit rock duo The
White Stripes.

 On an impulse, she played on Jack's drums in 1997.

 The two decided to form a band and began performing two months later, calling themselves The White Stripes because of their last name and Meg's affinity for
peppermint candy.

 The band quickly became a Detroit underground favorite, before reaching national, then international fame.

 White has been nominated for various awards as a part of the White Stripes, and has received four Grammy Awards.
</item 14>

<item 15>
American Hi-Fi
American Hi-Fi is an American rock band formed in Boston in 1998.

 The band consists of lead vocalist/rhythm guitarist Stacy Jones, lead guitarist Jamie Arentzen, bassist/backing vocalist Drew Parsons, and drummer Brian Nolan.

 Prior to the group's formation, Stacy Jones was well known for being a drummer in the successful alternative rock bands Veruca Salt and Letters to Cleo.

 American Hi-Fi has a close relationship with Miley Cyrus, whose band shares two members with American Hi-Fi.

 The group has a mixed musical style that includes influences from pop punk, alternative rock, and power pop.
</item 15>

<item 16>
The Studdogs
The band was signed by Orange Recordings in Los Angeles and toured all over the country, sharing bills with the Demolition Doll Rods, Bob Log III, The
Fleshtones, and Immortal Lee County Killers and a one-time show with the Suicide Girls Burlesque Tour in Orlando.

 While in the Studdogs, Rich Evans began promoting concerts under the tag "Mutiny Productions".

 He now heads the independent "Florida's Dying" label, promoting and releasing material from the Florida-underground music scene.

 Kyle Justin joined the band on drums in early 2002 to replace Jason, who was moving to Texas.

 Kyle vacated his position as drummer in 2003 to pursue a music career in Los Angeles.

 Eric Gebhardt left the band in 2005 to pursue a solo career under the alias Red Mouth.
</item 16>

<item 17>
The White Stripes
The White Stripes were an American rock duo formed in 1997 in Detroit, Michigan.

 The group consisted of Jack White (songwriter, vocals, guitar, piano, and mandolin) and Meg White (drums and vocals).

 After releasing several singles and three albums within the Detroit music scene, The White Stripes rose to prominence in 2002, as part of the garage rock
revival scene.

 Their successful and critically acclaimed albums "White Blood Cells" and "Elephant" drew attention from a large variety of media outlets in the United States
and the United Kingdom, with the single "Seven Nation Army" and its guitar line becoming their signature song.

 The band recorded two more albums, "Get Behind Me Satan" in 2005 and "Icky Thump" in 2007, and dissolved in 2011 after a lengthy hiatus from performing and
recording.
</item 17>

<item 18>
The entries cover diverse rock and metal releases, bands, and songs. Highlights include Bad Brains’ acclaimed, genre-blending *I Against I* (1986); Patty
Griffin’s *Impossible Dream* (2004); and Elysia Crampton’s collaborative *Demon City* (2016). Mastodon’s *Leviathan* draws on *Moby-Dick*. Several entries focus
on Nevermore, Sanctuary, and Warrel Dane, including *Dreaming Neon Black*, *
</item 18>

<item 19>
Profiles cover rock and metal acts, musicians, albums, and songs. Candlelight Red’s “Demons” and *Reclamation* were produced by Sevendust’s Morgan Rose; Louis
XIV reunited after a 2009 breakup. Mazzy Star’s sparse “Into Dust” features acoustic guitar and violin. Other highlights include Assembly of Dust’s Reid
Genauer, American Hi-Fi’s pop-punk mix, Mastodon’s *Leviathan*, Pantera’s shift to groove metal, and
</item 19>

<item 20>
The Halo Method
The Halo Method Is an American rock supergroup, formed in 2012 in Hollywood, California.

 It consisted of guitarist Ben Moody (We Are the Fallen, ex-Evanescence), drummer Miles McPherson, vocalist Lukas Rossi (ex-Rock Star Supernova, ex-Daylight
Division) and bassist Josh Newell (ex-In This Moment).
</item 20>
=== END ITEM id=2bc30dd7b21eb3a2 ===

=== ITEM id=cb7399f5ebd12d08 ===
Gold sentences and facts:
Sentence 0: War/Dance is a 2007 American documentary film written and directed by Sean Fine and Andrea Nix Fine and produced by Shine Global's Susan MacLaury, a professor at Kean University, and Albie Hecht.
  Fact 0.0: War/Dance is a 2007 American documentary film.
  Fact 0.1: War/Dance was written by Sean Fine and Andrea Nix Fine.
  Fact 0.2: War/Dance was directed by Sean Fine and Andrea Nix Fine.
  Fact 0.3: War/Dance was produced by Shine Global's Susan MacLaury.
  Fact 0.4: Susan MacLaury is a professor at Kean University.
  Fact 0.5: War/Dance was produced by Albie Hecht.
Sentence 1: The Sorrow and the Pity (French: Le Chagrin et la Pitié ) is a two-part 1969 documentary film by Marcel Ophüls about the collaboration between the Vichy government and Nazi Germany during World War II.
  Fact 1.0: The Sorrow and the Pity is a documentary film.
  Fact 1.1: The Sorrow and the Pity's French title is Le Chagrin et la Pitié.
  Fact 1.2: The Sorrow and the Pity is in two parts.
  Fact 1.3: The Sorrow and the Pity was released in 1969.
  Fact 1.4: The Sorrow and the Pity was made by Marcel Ophüls.
  Fact 1.5: The Sorrow and the Pity is about the collaboration between the Vichy government and Nazi Germany.
  Fact 1.6: That collaboration occurred during World War II.

Retrieved items:
<item 1>
American Hardcore (film)
American Hardcore: The History of American Punk Rock 1980-1986 is a documentary directed by Paul Rachman and written by Steven Blush.

 It is based on the book "" also written by Blush.

 It was released on September 22, 2006 on a limited basis.

 The film features some early pioneers of the hardcore punk music scene including Bad Brains, Black Flag, D.O.A., Minor Threat, Minutemen, SSD, and others.

 It was released on DVD by Sony Pictures Home Entertainment on February 20, 2007.
</item 1>

<item 2>
War/Dance
War/Dance is a 2007 American documentary film written and directed by Sean Fine and Andrea Nix Fine and produced by Shine Global's Susan MacLaury, a professor
at Kean University, and Albie Hecht.

 It was nominated for the 2008 Academy Award for Best Documentary Feature and received the Emmy Award for Best Documentary and Best Cinematography in 2010.
</item 2>

<item 3>
Poetry in Motion (film)
Poetry in Motion is a 1982 Canadian documentary film directed by Ron Mann featuring contemporary North American poetry and music.

 Featured are some of the Black Mountain poets, Beats, minimalist poets, and avant-garde poets.

 It was released in theaters, later being distributed on VHS, LaserDisc, and DVD.

 An extended CD-ROM version was also released.
</item 3>

<item 4>
We Are Poets
We Are Poets is a documentary film directed by Daniel Lucchesi and Alex Ramseyer-Bache.

 It follows six young poets from Leeds Young Authors performance poetry group in Leeds on their visit to the international Poetry Slam Competition in Washington
D.C, United States.

 It premièred at Europe's largest Documentary Film festival - Doc/Fest in Sheffield's Showroom Cinema on 11 June 2011, where it won the coveted Sheffield Youth
Jury Award.
</item 4>

<item 5>
Waiting for Happiness
The film presents typical Mauritanian moments of beauty, struggle, alienation, and humor, which are experienced by groups socially divided from each other, such
as Bidhan women drinking tea and gossiping, West African migrants passing through Mauritania to get to Europe (and finding an unsuccessful comrade washed
ashore).

 The young protagonist who has returned interacts with all of these groups as an outsider, as he struggles to remember even his own Hassaniya Arabic dialect,
but prefers instead French.

 Many of the themes and characters presage Sissako's 2014 film Timbuktu, and both explore liminal Sahel identities authentically situated in everyday life.

 Waiting for Happiness premiered at the 2002 Cannes Film Festival in the Un Certain Regard section.
</item 5>

<item 6>
The Shame of a City
The Shame of a City is a 2006 feature-length documentary, which premiered at the Philadelphia Film Festival.

 Filmmaker Tigre Hill chronicles the 2003 Philadelphia mayoral race between Democrat incumbent mayor John Street and Republican challenger Sam Katz.

 Early polls showed Katz with a small lead in this predominantly Democratic city but twenty-seven days before the election, an FBI bug was found in the mayor’s
office.

 The discovery at first seemed like a death knell to the Street campaign and a near certain victory for Katz.

 Yet this prediction was proven wrong when Street and his supporters successfully polarized the campaign by leveling accusations of instituational racial
prejudice and playing on historical skepticism of the Republican-controlled federal government.

 As a result, Street won re-election by a sixteen-point margin.
</item 6>

<item 7>
The Sorrow and the Pity
The Sorrow and the Pity (French: Le Chagrin et la Pitié ) is a two-part 1969 documentary film by Marcel Ophüls about the collaboration between the Vichy
government and Nazi Germany during World War II.

 The film uses interviews with a German officer, collaborators, and resistance fighters from Clermont-Ferrand.

 They comment on the nature of and reasons for collaboration.

 The reasons include antisemitism, anglophobia, fear of Bolsheviks and Soviet invasion, the desire for power, and simple caution.
</item 7>

<item 8>
Agony (film)
Agony (Russian: Агония , "Agoniya " ; U.S. theatrical/DVD title "Rasputin") is a film by Elem Klimov, made c.1973-75 and released in Western and Central Europe
in 1982 (USA and Soviet Union 1985), after protracted resistance from Soviet authorities.

 The film is notable for its rich, sometimes baroque style, its sumptuous recreation of episodes from the final year of Imperial Russia and the psychological
portraits of Grigori Rasputin and the Imperial family.
</item 8>

<item 9>
Buried Country
Buried Country is a highly regarded documentary film, book and soundtrack album and now also a stageshow as well.

 It is a prosopography, created by noted writer Clinton Walker, that tells the story of Australian country music in the Aboriginal community by focussing on the
genre's most important stars.
</item 9>

<item 10>
Beautiful Darling
Beautiful Darling: The Life and Times of Candy Darling, Andy Warhol Superstar is a 2010 feature-length documentary film about Candy Darling, the transgender
pioneer, actress and Andy Warhol Superstar.

 The film was written and directed by James Rasin and features Chloë Sevigny as "the voice of Candy Darling", reading from Candy's private diaries and letters.

 Patton Oswalt voices Andy Warhol and Truman Capote.

 Louis Durra composed the score.
</item 10>

<item 11>
In the Shadow of the Palms
In the Shadow of the Palms (2005) is a documentary produced and directed by the Australian filmmaker Wayne Coles-Janess.

 He filmed it in Iraq prior to, during and after the fall of Saddam Hussein after the United States invasion of 2003.

 An Arab-language film, it documents the changes in Iraqi society and the lives of ordinary Iraqis by focusing on a cross-section of individuals.
</item 11>

<item 12>
Tender Fictions
Tender Fictions is a 1996 autobiographical documentary film directed by American experimental filmmaker Barbara Hammer.

 It is the second of a trilogy of documentary films that includes "Nitrate Kisses" and "History Lessons".

 Together, the three films are sometimes known as the "History trilogy".

 "Tender Fictions" details Hammer's life and her attempts to "construct" a self.

 The film was nominated for a prize at the 1996 Sundance Film Festival.
</item 12>

<item 13>
First Kill
First Kill is a 2001 Dutch documentary film that revolves around the psychology of war.

 Important turning points in the Vietnam War are used to illustrate the effect of war on body and mind.

 The documentary consists of interviews with Michael Herr and several Vietnam veterans.

 The depth of the interviews provides insight into the feelings that accompany violence, fear, hate, seduction and pleasure.
</item 13>

<item 14>
Unchained Memories
Unchained Memories is a 2003 documentary film about the stories of former slaves interviewed during the 1930s as part of the Federal Writers' Project and
preserved in the WPA Slave Narrative Collection.

 This HBO film interpretation directed by Ed Bell and Thomas Lennon is a compilation of slave narratives, narrated by actors, emulating the original
conversation with the interviewer.

 The slave narratives may be the most accurate in terms of the everyday activities of the enslaved, serving as personal memoirs of more than two thousand former
slaves.

 The documentary depicts the emotions of the slaves and what they endured.

 The "Master" had the opportunity to sell, trade, or kill the enslaved, for retribution should one slave not obey.
</item 14>

<item 15>
Polio v/s Polio victims
Polio v/s Polio Victims is the National Award Winning Documentary film.

 The documentary won "Best Motivational/ Educational Film" at the 56th National Film Awards.

 The documentary follows a group of polio victims who took to the streets in 2008 to spread the message of the Pulse Polio Campaign.

 The film follows them as they go door to door, in various slums in Mumbai, to spread awareness about the upcoming "Pulse Polio Day".
</item 15>

<item 16>
Marcel Ophüls
Marcel Ophuls (] ; born 1 November 1927) is a documentary film maker and former actor, best known for his films "The Sorrow and the Pity" and "".
</item 16>

<item 17>
Baghdad ER
Baghdad ER is a documentary released by HBO on May 21, 2006.

 It shows the Iraq war from the perspective of a military hospital in Baghdad.

 It has some relatively disturbing scenes in it (e.g. amputations), therefore the U.S. Army is officially warning that military personnel watching it could
experience symptoms of post-traumatic stress disorder (PTSD).
</item 17>

<item 18>
The Great War (documentary)
The Great War is a 26-episode documentary series from 1964 on the First World War.

 The documentary was a co-production of the Imperial War Museum, the British Broadcasting Corporation, the Canadian Broadcasting Corporation and the Australian
Broadcasting Commission.

 The narrator was Michael Redgrave, with readings by Marius Goring, Ralph Richardson, Cyril Luckham, Sebastian Shaw and Emlyn Williams.

 Each episode is  40 minutes long.
</item 18>

<item 19>
In the Mirror of Maya Deren
The documentary In the Mirror of Maya Deren ("Im Spiegel der Maya Deren", 2002) is a film about avant garde filmmaker Maya Deren (1917-1961) by Austrian film
maker Martina Kudlacek.

 It is based on the biography "The Legend of Maya Deren".
</item 19>

<item 20>
All Ages: The Boston Hardcore Film
All Ages: The Boston Hardcore Film, a Gallery East Production in association with Stone Films/NYC, is a documentary directed by Drew Stone, which had its world
premier at the Independent Film Festival of Boston on April 27, 2012.

 The film features interviews, archival footage and the music of Boston’s early hardcore bands including Deep Wound, DYS, Gang Green, Impact Unit, Jerry's Kids,
Negative FX, SS Decontrol, The Freeze and The F.U.'s.

 Also featured in the film are interviews with renowned author Michael Patrick MacDonald ("Easter Rising", "All Souls"), Actress Christine Elise McCarthy,
Advertising Executive Jonathan Anastas, Thrasher Magazine Editor Jake Phelps, "American Hardcore" Director Paul Rachman, and Newbury Comics owner Michael
Dreese.

 "All Ages" has been released on DVD with numerous extras and director's commentary.
</item 20>
=== END ITEM id=cb7399f5ebd12d08 ===

=== ITEM id=8f13f6d1e722f987 ===
Gold sentences and facts:
Sentence 0: The Ming dynasty also engaged in a thriving trade with both Europe and Japan . The amount of silver flowing into the Ming dynasty was estimated by Joseph Needham at 300 million taels , which is equivalent to more than 190 billion dollars in today 's money . In addition to silver , the Ming also imported many European firearms , in order to ensure the modernness of their weapons .
  Fact 0.0: The Ming dynasty engaged in a thriving trade with both Europe and Japan.
  Fact 0.1: Joseph Needham estimated the amount of silver flowing into the Ming dynasty at 300 million taels.
  Fact 0.2: 300 million taels is equivalent to more than 190 billion dollars in today's money.
  Fact 0.3: In addition to silver, the Ming dynasty imported many European firearms.
  Fact 0.4: The Ming dynasty imported European firearms in order to ensure the modernness of their weapons.

Retrieved items:
<item 1>
Economy of the Ming dynasty
Many of these markets appeared in the rural countryside , where goods were exchanged and bartered . A second type of market that developed in China was the
urban - rural type , in which rural goods were sold to urban dwellers . This was particular the case when landlords decided to reside in the cities , and use
income coming from rural land holding to facilitate exchange in the cities . Another way this type of market was used was professional merchants who bought
rural goods in large quantities . The third type of market was the `` national market '' which was developed during the Song dynasty but particularly enhanced
during the Ming . This market involved not only the exchange described above , but also products produced directly for the market . Unlike earlier dynasties ,
many Ming peasants were no longer producing only products they needed ; many of them produced products for the market , which then they sold at a profit . Trade
and investment ( edit ) Main article : Haijin In the early Ming , after the devastation of the war which expelled the Mongols , the Hongwu Emperor imposed
severe restrictions on trade ( the `` haijin '' ) .
</item 1>

<item 2>
World population
At the founding of the Ming Dynasty in 1368 , China 's population was reported to be close to 60 million ; toward the end of the dynasty in 1644 , it may have
approached 150 million . England 's population reached an estimated 5.6 million in 1650 , up from an estimated 2.6 million in 1500 . New crops that were brought
to Asia and Europe from the Americas by Portuguese and Spanish colonists in the 16th century are believed to have contributed to population growth . Since their
introduction to Africa by Portuguese traders in the 16th century , maize and cassava have similarly replaced traditional African crops as the most important
staple food crops grown on the continent . The pre-Columbian North American population probably numbered somewhere between 2 million and 18 million . Encounters
between European explorers and populations in the rest of the world often introduced local epidemics of extraordinary virulence . According to the most extreme
scholarly claims , as many as 90 % of the Native American population of the New World died due to Old World diseases such as smallpox , measles and influenza .
</item 2>

<item 3>
Economy of the Ming dynasty
Taiwan Financial innovations Paper money Retrieved from `` https://en.wikipedia.org/w/index.php?title=Economy_of_the_Ming_dynasty&oldid=819567392 '' Categories
: Ming dynasty Economic history of China Medieval economics 16th - century economic history 17th - century economic history Hidden categories : CS1 maint : Uses
editors parameter Articles needing additional references from October 2010 All articles needing additional references Talk Contents About Wikipedia Čeština Edit
links This page was last edited on 10 January 2018 , at 02 : 37 . Text is available under the Creative Commons Attribution - ShareAlike License ; additional
terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation ,
Inc. , a non-profit organization . About Wikipedia
</item 3>

<item 4>
Migration in China
Executive Council Shanghai Stock Exchange ( SSE Composite Index ) Shenzhen Stock Exchange ( SZSE Component Index ) Dalian Commodity Exchange Shanghai Metal
Exchange Zhengzhou Commodity Exchange Hedge fund industry Accounting Government institutions National Development and Reform Commission Ministry of Finance
Ministry of Commerce Ministry of Industry and Information Technology SASAC State Administration for Industry and Commerce State Administration of Taxation All -
China Federation of Trade Unions China Council for the Promotion of International Trade General Administration of Customs China Banking Regulatory Commission
China Securities Regulatory Commission China Insurance Regulatory Commission State Administration of Foreign Exchange Statistics All - China Federation of
Industry and Commerce CITIC Group China Investment Corporation National Energy Commission China - Africa Development Fund Development International rankings
Social welfare Poverty Corruption Standard of living Foreign aid Urbanization Internal migration Emigration Rural credit cooperative National economic
initiatives Belt and Road Initiative Go Out policy Made in China 2025 National Innovative Enterprises Youth Business China Regional economic initiatives Pearl
River Delta Economic Zone Bohai Economic Rim China Western Development Rise of Central China Plan Northeast China Revitalization Western Taiwan Straits Economic
Zone Yangtze River Delta Economic Zone Beibu Gulf Economic Rim Central Plains Economic Zone Closer Economic Partnership Arrangements ( Hong Kong ) Mainland and
Macau Closer Economic Partnership Arrangement Events 2005 -- 2011 property bubble
</item 4>

<item 5>
Economy of the Ming dynasty
Ming tombs Imperial Tombs of the Ming and Qing Dynasties Society & Culture Ming poetry Ming dynasty painting Four Masters of the Ming dynasty Wu School Zhe
school Chinese lacquerware table Ming presentation porcelain Covered jar with carp design Yongning Temple Stele Economy of the Ming dynasty Ming dynasty Tai
history Islam during the Ming dynasty Other topics House of Zhu History of Ming Ming official headwear Ming Great Wall Sino - Tibetan relations during the Ming
dynasty Wokou Economic history of China Imperial China ( pre-1912 ) Han dynasty Song dynasty Ming dynasty Modern China ( 1912 -- present ) 1912 - 1949 1949 --
present Industrialization Economic Reform Technological and industrial history Contemporary economy Hong Kong Macau Taiwan Financial innovations Paper money
Retrieved from `` https://en.wikipedia.org/w/index.
</item 5>

<item 6>
Economy of the Ming dynasty
( eds . ) , The Ming Dynasty , 1 398 -- 1644 , Part 2 , The Cambridge History of China , 8 , Cambridge : Cambridge University Press , pp. 106 -- 172 , ISBN 978
- 0 - 521 - 24333 - 9 CS1 maint : Uses editors parameter ( link ) External links ( edit ) China 's GDP in the Ming Dynasty Guan Hanhui David Daokui Li Ming
dynasty topics History Early ( 1368 -- 1435 ) Red Turban Rebellion Ming conquest of Yunnan Ming - Mong Mao War Ming campaign against the Uriankhai Battle of
Buir Lake Ming -- Mong Mao Intervention Jingnan Campaign Ming treasure voyages Ming -- Turpan conflict Ming -- Hồ War Battle of Kherlen Ming -- Kotte War Lam
Sơn uprising Yongle Emperor 's campaigns against the Mongols Rule of Ren and Xuan Middle ( 1435 -- 1572 ) Luchuan -- Pingmian campaigns Tumu Crisis Rebellion of
Cao Qin Miao Rebellions Prince of Anhua rebellion Prince of Ning rebellion Malayan -- Portuguese war Japanese missions to Ming China Ningbo Incident Great Rites
Controversy
</item 6>

<item 7>
Economy of the Ming dynasty
These privately made `` sycee '' first came into use in Guangdong , spreading to the lower Yangtze sometime before 1423 , the year it became acceptable for
payment of tax obligations . In the mid-15th century , the paucity of circulating silver caused a monetary contraction and extensive reversion to barter . The
problem was met through smuggled , then legal , importation of Japanese silver ( mostly through the Portuguese and Dutch ) and Spanish silver from Potosí
carried on the Manila galleons . Provincial taxes were required to be paid in silver in 1465 ; the salt tax , in 1475 ; and corvée exemptions , in 1485 . By the
late Ming , the amount of silver being used was extraordinary : at a time when English traders considered tens of thousands of pounds an exceptional fortune ,
the Zheng clan of merchants regularly engaged in transactions valued at millions of taels .
</item 7>

<item 8>
Economy of the Ming dynasty
Economy of the Ming dynasty - wikipedia Economy of the Ming dynasty Jump to : navigation , search This article needs additional citations for verification .
Please help improve this article by adding citations to reliable sources . Unsourced material may be challenged and removed . ( October 2010 ) ( Learn how and
when to remove this template message ) The Ming Empire around 1580 The economy of the Ming dynasty ( 1368 -- 1644 ) of China was the largest in the world during
that period . It is regarded as one of China 's three golden ages ( the other two being the Han and Song periods ) . The period was marked by the increasing
political influence of the merchants , the gradual weakening of imperial rule , and technological advances .
</item 8>

<item 9>
Economy of the Ming dynasty
rebellion Malayan -- Portuguese war Japanese missions to Ming China Ningbo Incident Great Rites Controversy Renyin Plot Jiajing wokou raids Single whip law Late
( 1572 -- 1683 ) Bozhou rebellion Ordos Campaign Japanese invasions of Korea Donglin movement Sino - Dutch conflicts She - An Rebellion Battle of Beijing Qing
conquest of the Ming Battle of Shanhai Pass Southern Ming Government Emperor List Family tree Grand Secretariat Eastern Depot Imperial Clan Court Imperial
Commissioner Grand coordinator Jinyiwei Tusi Military Military conquests of the Ming dynasty Nine Garrisons of the Ming dynasty Shenjiying Gunpowder weapons in
the Ming dynasty Army of the Ming dynasty Special regions Yunnan under Ming rule Fourth Chinese domination of Vietnam Manchuria under Ming rule Compilations &
Documents History of Yuan The Hundred - word Eulogy Huang - Ming Zuxun Yongle Encyclopedia Collected Statutes of the Ming Dynasty Ming Shilu Luso - Chinese
agreement ( 1554 ) Palaces and Mausoleums Forbidden City Chaotian Palace Ming Xiaoling Mausoleum Ming Ancestors Mausoleum Ming tombs Imperial Tombs of the Ming
and Qing Dynasties Society & Culture Ming poetry Ming
</item 9>

<item 10>
Economy of the Ming dynasty
387 , ISBN 0521243335 . Jump up ^ Brook , Timothy ( 1998 ) , The Confusions of Pleasure : Commerce and Culture in Ming China , Berkeley : University of
California Press , p. 208 , ISBN 0 - 520 - 22154 - 0 . ^ Jump up to : Li Bo , Zheng Yin , `` 5000 years of Chinese history '' , Inner Mongolian People 's
publishing corp , 2001 , ISBN 7 - 204 - 04420 - 7 , pp. 994 -- 997 . ^ Jump up to : Twitchett , Denis ; John K. Fairbank . the Ming dynasty part 2 ( May 1987 )
, The Cambridge History of China , ISBN 978 - 0 - 521 - 24327 - 8 , pp. 497 -- 498 . Jump up ^ Huang , Ray ( 1998 ) , `` The Ming fiscal administration '' , in
Twitchett , Denis and Fairbank , John K. ( eds . )
</item 10>

<item 11>
Economy of the Ming dynasty
See also ( edit ) Economic history of China Economy of the Han dynasty Economy of the Song dynasty References ( edit ) Jump up ^ Von Glahn , Richard ( 1996 ) ,
Fountain of Fortune : Money and Monetary Policy in China , 1000 -- 1700 , Berkeley : University of California Press , pp. 90 -- 1 , ISBN 0 - 520 - 20408 - 5 .
Jump up ^ Fairbank , John K. ; et al. ( 2006 ) , China : A New History ( 2nd ed . ) , Cambridge : Harvard University Press , p. 134 , ISBN 0 - 674 - 01828 - 1 .
Jump up ^ Atwell , William S. ( 1998 ) , `` Ming China and the Emerging World Economy , c. 1470 -- 1650 '' , The Cambridge History of China , Vol. 8 : The Ming
Dynasty : 1368 -- 1644 , Cambridge : Cambridge University Press , p. 387 , ISBN 0521243335 .
</item 11>

<item 12>
Economy of the Ming dynasty
Contents ( hide ) 1 Currency 2 Manufactures 2.1 Privatization 2.2 Emergence of wage labor 3 Early encouragement of agriculture under Hongwu 3.1 Emergence of
commercial plantations 3.2 Rural markets during the Ming 4 Trade and investment 4.1 Taxation 4.2 Weakening of the state 4.3 Sprouts of capitalism 5 See also 6
References 7 External links Currency ( edit ) Further information : Ming dynasty coinage The early Ming dynasty attempted to use paper currency , with outflows
of bullion limited by its ban on private foreign commerce . Like its forebears , the currency experienced massive counterfeiting and hyperinflation . ( In 1425
, Ming notes were trading at about 0.014 % of its original value under the Hongwu Emperor . ) The notes remained in circulation as late as 1573 but their
printing was ended in 1450 . Minor coins were minted in base metals , but trade mostly occurred using silver ingots . As their purity and exact weight varied ,
they were treated as bullion and measured in tael .
</item 12>

<item 13>
Economy of the Ming dynasty
A new class of wage laborers sprung up where none had existed before . In Jingde alone , it was reported that there were no less than 300 pottery factories ,
all operated by wage laborers . Early encouragement of agriculture under Hongwu ( edit ) In order to recover from rule of the Mongols and the wars that followed
them , the Hongwu Emperor enacted pro-agricultural policies . The state invested extensively in agricultural canals , reduced taxes on agriculture to 1 / 30 of
the output , and later to 1.5 % of agricultural output . Ming farmers also introduced many innovations such as water - powered plows , and new agricultural
methods such as crop rotation . This led to a massive agricultural surplus that became the basis of a market economy . Emergence of commercial plantations (
edit ) The Ming saw the rise of commercial plantations who produced crops suitable to their regions . Tea , fruits , paint and other goods were produced on a
massive scale by these agricultural plantations . Regional patterns of production established during this period continued into the Qing dynasty . The Columbian
exchange brought crops such as corn with these foreign crops .
</item 13>

<item 14>
Economy of the Ming dynasty
Some merchants were reputed to have a treasure of 30 million taels . Taxation ( edit ) Ming taxation was light . Taxes on agriculture were only 1 / 30 of
agricultural produce , and were later reduced to 1 / 50 of produce . Taxes on commerce amounted to 1 / 30 of commerce also , but was later reduced to 1.5 % .
These low taxes spurred trade , but severely weakened the state . Salt , as in earlier dynasties , was an important source of state revenue , but required
constant and competent management . With the coming of the Little Ice Age in the 17th century , the state 's low revenues and its inability to raise taxes
caused massive deficits , and large numbers of Ming troops defected or rebelled because they had not been paid . Weakening of the state ( edit ) During the Ming
, the controls imposed on the economy were gradually relaxed . State monopolies on salt and iron ended as these and other industries were privatized . Taxes
were reduced from the high levels under the Mongol Yuan , and the Ming had one of the lowest tax rates ( per person ) in the world .
</item 14>

<item 15>
Economy of the Ming dynasty
Believing that agriculture was the basis of the economy , Hongwu favored that industry over all else , including that of merchants . After his death , most of
his policies were reversed by his successors . By the late Ming , the state was losing power to the very merchants which Hongwu had wanted to restrict . The
Ming dynasty also engaged in a thriving trade with both Europe and Japan . The amount of silver flowing into the Ming dynasty was estimated by Joseph Needham at
300 million taels , which is equivalent to more than 190 billion dollars in today 's money . In addition to silver , the Ming also imported many European
firearms , in order to ensure the modernness of their weapons . Trade and commerce thrived in this liberalized economy , and was aided by the construction of
canals , roads , and bridges by the Ming government . The Ming saw the rise of several merchant clans such as the Huai and Jin clans , who disposed of large
amounts of wealth . The gentry and merchant classes started to fuse , and the merchants gained power at the expense of the state . Some merchants were reputed
to have a treasure of 30 million taels .
</item 15>

<item 16>
Economy of the Ming dynasty
However , a second silver contraction occurred in the mid-17th century when King Philip IV began enforcing laws limiting direct trade between Spanish South
America and China at about the same time the new Tokugawa shogunate in Japan restricted most of its foreign exports , cutting off Dutch and Portuguese access to
its silver . The dramatic spike in silver 's value in China made payment of taxes nearly impossible for most provinces . In extremis , the government even
resumed use of paper currency amid Li Zicheng 's rebellion . Manufactures ( edit ) Privatization ( edit ) Another key feature of the Ming manufacturing industry
was privatization . Unlike the Song , in which state - owned enterprises played a large role , the Ming reverted to the old laissez faire policies of the Han by
privatizing the salt and tea industries . By the middle of the Ming dynasty , powerful groups of wealthy merchants had replaced the state as the dominant movers
behind Chinese industry . Emergence of wage labor ( edit ) The Ming government abolished the mandatory forced labor by peasants used in early dynasties and
replaced it with wage labor . A new class of wage laborers sprung up where none had existed before .
</item 16>

<item 17>
Economy of the Ming dynasty
The entire foreign trade , which was estimated at up to 300 million taels , provided the Ming with a tax of only about 40,000 taels a year . When the Wanli
Emperor sought to increase the salt tax , his measures were opposed by violence and the eunuchs he sent to collect the tax were beheaded by local officials .
Sprouts of capitalism ( edit ) Investment and capital moved off the land and were poured into ventures . Continuing the trend from the Song , Ming investors
poured large amounts of capital into ventures and reaped high profits . Many Chinese scholars believe the Ming was the dynasty in which the `` sprouts of
capitalism '' emerged in China , only to be suppressed by the Qing Dynastry . This theory was widely promoted by Communist scholars during the Maoist period ,
and suffers from that period 's general condemnation of the Manchu Qing , who were accused of mis - managing the Chinese state in the face of foreign
encroachment .
</item 17>

<item 18>
Economy of the Ming dynasty
The Columbian exchange brought crops such as corn with these foreign crops . During the Ming , specialized areas also popped up planting large numbers of cash
crops that could be sold at markets . Large numbers of peasants abandoned the land to become artisans . The population of the Ming boomed ; estimates for the
population of the Ming range from 160 to 200 million . Rural markets during the Ming ( edit ) Ming agriculture was much changed from the earlier areas ; firstly
, gigantic areas , devoting and specializing in cash crops , sprung up to demand from the new market economy . Secondly , agricultural tools and carts , some
water - powered , help to create a gigantic agricultural surplus which formed the basis of the rural economy . Besides rice , other crops were grown on a large
scale . Although images of autarkic farmers who had no connection to the rest of China may have some merit for the earlier Han and T'ang dynasties , this was
certainly not the case for the Ming dynasty . During the Ming dynasty , the increase in population and the decrease in quality land made it necessary that
farmers make a living off cash crops .
</item 18>

<item 19>
Beijing
Two generations later , Kublai Khan ordered the construction of Dadu ( or Daidu to the Mongols , commonly known as Khanbaliq ) , a new capital for his Yuan
dynasty to the northeast of the Zhongdu ruins . The construction took from 1264 to 1293 , but greatly enhanced the status of a city on the northern fringe of
China proper . The city was centered on the Drum Tower slightly to the north of modern Beijing and stretched from the present - day Chang'an Avenue to the
northern part of Line 10 subway . Remnants of the Yuan rammed earth wall still stand and are known as the Tucheng . Ming dynasty One of the corner towers of the
Forbidden City , which was built by Emperor Yongle in Ming dynasty . In 1368 , soon after declaring the new Hongwu era of the Ming dynasty , the rebel leader
Zhu Yuanzhang sent an army to Khanbaliq and conquered it . Since the Yuan continued to occupy Shangdu and Mongolia , however , Dadu was renamed to Beiping as
used to supply the military garrisons in the area .
</item 19>

<item 20>
Migration in China
Great Leap Forward Four Modernizations Socialist market economy `` Grasping the large , letting go of the small '' Scientific Development Concept Historical GDP
Industries Industry ( history ) Advanced materials Aquaculture Automotive Aviation Aircraft Aerospace Beer Biotechnology Business process outsourcing Cement
Container Cotton Electric motor Electric power Electronics Film Fishing Gambling Hedge fund Internet Media Mining ( Gold mining ) Mobile phone Online gaming
Pearl farming Pharmaceuticals & Pharmacy Publishing & Academic publishing Radio Railway ( Equipment ) Rare earth Real estate Renewable energy Securities Sex
toys Shipping Silk Software Steel Telecommunications Television ( Digital ) Tourism Textiles Video gaming Wine Development Zones Special Economic Zones Suzhou
Industrial Park Dalian Software Park Zhangjiang Hi - Tech Park Metropolitan regions of China Energy Energy policy Coal Oil Oil shale Oil refineries Nuclear
Renewable Wind Solar Geothermal Trade and infrastructure Trade history World Trade Center Transport Communications Postal history Tourism Shipping Illegal drug
trade Hong Kong Trade Development Council Ports Water supply and sanitation Exports Trading partners Law and regulations Tax system Labor contract law Labor
relations Food safety Intellectual property Finance and banking Financial system Financial services Chinese currency Chinese yuan Renminbi China Banknote
Printing and Minting Corporation Banking History Central bank Other banks Foreign exchange reserve Beijing Financial Street Stock Exchange Executive Council
Shanghai Stock Exchange ( SSE Composite Index ) Shenzhen Stock Exchange ( SZSE Component Index )
</item 20>
=== END ITEM id=8f13f6d1e722f987 ===

=== ITEM id=f2cbef85a430af90 ===
Gold sentences and facts:
Sentence 0: Kelechukwu "Kele" Okereke (born 13 October 1981), also known by the mononym Kele, is a British musician, best known as the lead singer and rhythm guitarist of the indie rock band Bloc Party.
  Fact 0.0: Kelechukwu 'Kele' Okereke was born on 13 October 1981.
  Fact 0.1: Kelechukwu 'Kele' Okereke is also known by the mononym Kele.
  Fact 0.2: Kelechukwu 'Kele' Okereke is a British musician.
  Fact 0.3: Kelechukwu 'Kele' Okereke is best known as the lead singer and rhythm guitarist of the indie rock band Bloc Party.
Sentence 1: Jon Hume (born 6 November 1983) is the lead singer of Evermore.
  Fact 1.0: Jon Hume was born on 6 November 1983.
  Fact 1.1: Jon Hume is the lead singer of Evermore.
Sentence 2:  Jon is the eldest of the three brothers who make up the New Zealand band Evermore.
  Fact 2.0: Jon is the eldest of the three brothers.
  Fact 2.1: The three brothers make up the New Zealand band Evermore.
  Fact 2.2: Evermore is a New Zealand band.

Retrieved items:
<item 1>
Dreaming Neon Black
Dreaming Neon Black is the third full-length album released by Seattle progressive metal band Nevermore, and was released through Century Media in 1999.

 Unlike its predecessor, "The Politics of Ecstasy", this album is very emotional and contains many slower, ballad-type songs.

 It is also notable that "Dreaming Neon Black" is a concept album of sorts.

 According to Nevermore's lead singer, Warrel Dane, "it's a very simple story about a man who slowly goes insane after losing a woman that he was very close to.

 Progressive levels of insanity are expressed in the songs, he goes through phases of denial and self-blame, blaming God, then denouncing God.

 The ending is a little...tragic, a little depressing.

 Shakesperian.

 Everybody dies, it's all happy."

, which may be based on an event in the life of Dane.

 Supposedly, his old girlfriend left him when she joined a religious cult and was never heard from again, and he began having nightmares of her crying out to
him as she drowned.

 This has been confirmed by Warrel himself in an older interview.
</item 1>

<item 2>
Dann Hume
Dann Hume (born Daniel Benjamin Cobbe, 1 September 1987, Whangaparaoa, New Zealand) is a singer-songwriter and record producer.

 Hume is the youngest of three brothers (with Peter Hume and Jon Hume) who make up the alternative rock band, Evermore since 1999.
</item 2>

<item 3>
Evermore (Evermore album)
Evermore is the self-titled international debut album by New Zealand rock band Evermore, which was also released in Australia and New Zealand on 12 March 2010.

 The album is a collection of songs from the band's entire history, as well as three new songs including the single "Underground".
</item 3>

<item 4>
Myron (duo)
Myron is a Swiss pop-rock duo based singing in English language and made up of lead singer Emanuel "Manu" Gut (also widely known by his stage name Manu-L) and
songwriter, guitarist and bass player Chris Haffner.

 The two met while working as studio musicians and they formed the band in 2003, in Basel, Switzerland.

 The band signed with Columbia Records of Sony BMG in 2007, and has released four albums and a number of singles that charted in Switzerland, with the single
"One Step Closer" being their biggest hit.

 The duo's sound is primarily soft contemporary rock with a definite melodic twist, and soul and pop/country influences.

 The duo that performs its concerts with a full live band including drummer, guitarist and keyboardist is signed to the Columbia Records label, part of Sony
Music Entertainment.
</item 4>

<item 5>
Jon Hume
Jon Hume (born 6 November 1983) is the lead singer of Evermore.

 He is a singer-songwriter, multi-instrumentalist, Record Producer and Studio owner.

 Jon is the eldest of the three brothers who make up the New Zealand band Evermore.
</item 5>

<item 6>
Between the Lines (Evermore song)
"Between the Lines" is the first single by Evermore, taken from their third studio album "".

 Evermore's Jon Hume said that "Between the Lines was the first song to come out of a search for a new musical experience as a band."

 It was released as a free download on Evermore's official website on 10 November 2008.
</item 6>

<item 7>
The Shins
The Shins are an American indie rock band from Albuquerque, New Mexico, formed in 1996.

 The band's current lineup consists of James Mercer (vocals, guitar, songwriter), Jon Sortland (drums), Mark Watrous (guitar), Casey Foubert (guitar), Yuuki
Matthews (bass), and Patti King (keyboards).

 The band is based in Portland, Oregon.
</item 7>

<item 8>
Heavenly Creatures
Heavenly Creatures is a 1994 New Zealand psychological drama directed by Peter Jackson, from a screenplay he co-wrote with his partner, Fran Walsh, about the
notorious 1954 Parker–Hulme murder case in Christchurch, New Zealand.

 The film features Melanie Lynskey and Kate Winslet in their screen debuts with supporting roles by Sarah Peirse, Diana Kent, Clive Merrison, and Simon
O'Connor.

 The main premise deals with the relationship between two teenage girls, Pauline Parker and Juliet Hulme, who murder Parker's mother.

 The events of the film cover the period from their meeting in 1952 to the murder in 1954.
</item 8>

<item 9>
Running (Evermore song)
"Running" is the lead single by alternative rock band Evermore, taken from their second studio album, "Real Life" (July 2006).

 It was written by backing vocalist and drummer, Dann Hume.

 It was issued on 3 June, ahead of the album.

 It was co-produced by Jon with John Alagía (Dave Matthews Band, John Mayer).

 It peaked at No. 4 on their native RIANZ Singles Chart in New Zealand and No. 5 on their adopted country of Australia's ARIA Singles Chart.
</item 9>

<item 10>
Dave Hemingway
Dave Hemingway (born David Robert Hemingway, 20 September 1960) is an English musician and songwriter, and was a vocalist for the Hull-based band The Beautiful
South until they disbanded in 2007.

 Previously he had been a member of The Housemartins.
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
Kele Okereke
Kelechukwu "Kele" Okereke (born 13 October 1981), also known by the mononym Kele, is a British musician, best known as the lead singer and rhythm guitarist of
the indie rock band Bloc Party.
</item 12>

<item 13>
He Will Have His Way
He Will Have His Way is a compilation album featuring male Australian and New Zealand musicians performing songs written by Neil Finn and Tim Finn (The Finn
Brothers), who are best known as members of Split Enz and Crowded House.

 It was released on 12 November 2010 and is a sequel to "She Will Have Her Way", a 2005 album featuring female Australian and New Zealand musicians.

 The two albums were later released together with extra tracks as the double CD "They Will Have Their Way".
</item 13>

<item 14>
The Halo Method
The Halo Method Is an American rock supergroup, formed in 2012 in Hollywood, California.

 It consisted of guitarist Ben Moody (We Are the Fallen, ex-Evanescence), drummer Miles McPherson, vocalist Lukas Rossi (ex-Rock Star Supernova, ex-Daylight
Division) and bassist Josh Newell (ex-In This Moment).
</item 14>

<item 15>
Keri Hulme
Keri Hulme (born 9 March 1947) is a New Zealand writer.

 Her only novel, "The Bone People", won the Booker Prize in 1985.
</item 15>

<item 16>
Light Surrounding You
"Light Surrounding You" is the second single by alternative rock band, Evermore, taken from their second studio album, "Real Life" (June 2006).

 It was written by Dann Hume, the group's drummer and lead singer and guitarists Jon Hume.

 The record is co-produced by Jon Hume.

 The song was released in October 2006 and peaked at No. 15 on the RIANZ Singles Chart in New Zealand and number one on the ARIA Singles Chart, making it
Evermore's most successful single in Australia.

 It was the first single by a New Zealand artist to top the Australian charts since "How Bizarre" by OMC in 1996.
</item 16>

<item 17>
The Lumineers
The Lumineers are an American folk rock/Americana band based in Denver, Colorado.

 The founding members are Wesley Schultz (lead vocals, guitar) and Jeremiah Fraites (drums, percussion).

 Schultz and Fraites began writing and performing together in Ramsey, New Jersey in 2005.

 Cellist and vocalist Neyla Pekarek joined the band in 2010.

 The Lumineers emerged as one of the most popular folk rock/Americana artists during the revival of those genres and their growing popularity in the 2010s.

 The band's stripped back raw sound draws heavily from artists that influenced Schultz and Fraites such as Bruce Springsteen, Bob Dylan and Tom Petty.

 They are known for their energetic live shows and several international hit singles including "Ho Hey”, “Stubborn Love”, “Ophelia” and “Cleopatra”.

 The band has become one of the top touring bands in the U.S. and also sells out shows around the world.
</item 17>

<item 18>
Onyx (Cornish band)
The Onyx or Onyx is a psychedelic rock band formed in Wadebridge, Cornwall, UK in 1965.

 Out of the ashes of Rick & The Hayseeds the band came to be known as The Onyx Set, named after an Onyx ring owned by original band member Mike Black-Borow.

 After various changes in the line-up they shortened their name to The Onyx and the classic line-up was formed.

 The band members were: guitarist Alan Hodge, who had previously played with various local bands such as The Buccaneers and The Fabulous Jaguars, vocalist Tony
Priest, bassist Dick Bland, keyboard player Steve Cotton and drummer Roger Dell.
</item 18>

<item 19>
Nevermore (album)
Nevermore is the eponymous debut studio album by American heavy metal band Nevermore, released on February 14, 1995 by Century Media Records.

 It was singer Warrel Dane and bassist Jim Sheppard's first release after departing from their previous band, Sanctuary, in 1994.

 Having recruited drummer Van Williams and former Sanctuary touring guitarist Jeff Loomis, they formed the band Nevermore and began anew.
</item 19>

<item 20>
Nevermore
Nevermore is an American progressive metal band from Seattle, Washington, United States.

 Formed in 1991, they are known to incorporate elements from various styles such as power metal, modern hard rock, classic heavy metal and technical thrash
metal.

 The band has been on hiatus since 2011, due to personal issues between the band members.

 In April 2015, lead singer Warrel Dane confirmed that Nevermore has not disbanded, and there is a possibility for them to continue in the next two years with
another album.
</item 20>
=== END ITEM id=f2cbef85a430af90 ===
