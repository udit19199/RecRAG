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

=== ITEM id=4b57964239258ac3 ===
Gold sentences and facts:
Sentence 0: Race to Nowhere is a 2009 documentary film written by Maimone Attia and directed by Vicki Abeles and Jessica Congdon.
  Fact 0.0: Race to Nowhere is a 2009 documentary film.
  Fact 0.1: Race to Nowhere was written by Maimone Attia.
  Fact 0.2: Race to Nowhere was directed by Vicki Abeles.
  Fact 0.3: Race to Nowhere was directed by Jessica Congdon.
Sentence 1: SlamNation is a documentary film by director Paul Devlin.
  Fact 1.0: SlamNation is a documentary film.
  Fact 1.1: SlamNation was directed by Paul Devlin.
Sentence 2:  The film follows the National Poetry Slam in Portland, Oregon.
  Fact 2.0: SlamNation follows the National Poetry Slam.
  Fact 2.1: The National Poetry Slam is in Portland, Oregon.

Retrieved items:
<item 1>
Rick Ray
Rick Ray is an American filmmaker best known for his 2006 documentary film 10 Questions for the Dalai Lama which he wrote, filmed and directed.

 His documentary "Lynching Charlie Lynch", about the trials of former medical marijuana dispensary owner Charles C. Lynch, premiered at the 2011 San Luis Obispo
International Film Festival on March 9.
</item 1>

<item 2>
Tender Fictions
Tender Fictions is a 1996 autobiographical documentary film directed by American experimental filmmaker Barbara Hammer.

 It is the second of a trilogy of documentary films that includes "Nitrate Kisses" and "History Lessons".

 Together, the three films are sometimes known as the "History trilogy".

 "Tender Fictions" details Hammer's life and her attempts to "construct" a self.

 The film was nominated for a prize at the 1996 Sundance Film Festival.
</item 2>

<item 3>
The entries span film, television, documentaries, and film distribution: Philippine series Sine Novela adapts Viva classics; The Doom Generation (1995) is Gregg
Araki’s violent “Teenage Apocalypse” film; Naked Gun 33⅓ concludes its comedy trilogy, while Naked City (1958–63) is a semi-documentary police drama. Night Life
is a zombie comedy; The Runaways portrays the band’s formation and Currie-Jett relationship. Consolidated Film Industries was
</item 3>

<item 4>
The entries cover documentaries on Boston hardcore (All Ages, 2012), punk (Punk’s Not Dead, 2007; American Hardcore, 2006), bipolar disorder, artistic aging,
slavery, archaeology, bookstores, and Charles Bukowski; plus Barbara Hammer’s autobiographical Tender Fictions. Fiction films include Bakshi’s acclaimed X-rated
Heavy Traffic, Heavyweights, several American Pie and Bring It On sequels, Schrader’s Hardcore, Blue Collar, and The
</item 4>

<item 5>
Traceroute (film)
Traceroute is a 2016 Austrian/American documentary film directed by Johannes Grenzfurthner.

 The autobiographical documentary and road movie deals with the history, politics and impact of nerd culture.

 Grenzfurthner calls his film a "personal journey into the uncharted depths of nerd culture, a realm full of dangers, creatures and more or less precarious
working conditions", an attempt to "chase the ghosts of nerddom's past, present and future."

 The film was co-produced by art group monochrom and Reisenbauer Film.

 It features music by Kasson Crooker, Hans Nieswandt, and many others.
</item 5>

<item 6>
Gasland
Gasland is a 2010 American documentary written and directed by Josh Fox.

 Nominated for an Academy Award for Best Documentary in 2011, the film focuses on communities in the United States affected by natural gas drilling and,
specifically, a method of horizontal drilling into shale formations known as hydraulic fracturing.

 The film was a key mobilizer for the anti-fracking movement, and "brought the term 'hydraulic fracturing' into the nation's living rooms" according to "The New
York Times".

 The film was nominated for the Academy Award for Best Documentary Feature.
</item 6>

<item 7>
SlamNation
SlamNation is a documentary film by director Paul Devlin.

 The film follows the National Poetry Slam in Portland, Oregon.
</item 7>

<item 8>
This Is the Life (2008 film)
This is the Life is a 2008 documentary film directed by Ava DuVernay, which chronicles the alternative hip hop movement that flourished in 1990s Los Angeles and
its legendary center, the Good Life Cafe.
</item 8>

<item 9>
Bukowski (1973 film)
Bukowski is a 1973 documentary film produced by Taylor Hackford and directed by Richard Davies that follows Los Angeles poet Charles Bukowski to San Francisco
for a poetry reading.

 The full 60-minute documentary begins with footage of Bukowski in his Los Angeles home and neighborhood as he discusses his history as a postal worker as well
as his approach to and perspective on poetry.

 The film then shows him flying with Linda King to San Francisco for the poetry reading followed by interactions with attendees after the show.

 One night the window of his room is broken during a fight between some guests and then a fight between Charles and Linda causes her to leave.

 Interviews follow with Liza and Linda about their relationship with Charles.

 Bukowski is shown betting at the track and explaining his betting strategy.
</item 9>

<item 10>
Alice Walker: Beauty in Truth
Alice Walker: Beauty in Truth is a documentary film directed by Pratibha Parmar, made by Kali Films production company.

 The film follows the life of the Pulitzer Prize-winning author, poet and activist Alice Walker.

 Shooting began in May 2011.

 It was aired on the BBC on Monday July 8, 2013, and on PBS on February 7, 2014.
</item 10>

<item 11>
The entries survey documentaries, films, TV, and film-related concepts: Los Angeles hip-hop, Aboriginal country music, Latin American politics, oceans, nerd
culture, Iraqi life and war, Bougainville, education, disability, poetry, surfing, and family relationships. Featured works include *Gasland*, *Baghdad ER*,
*War/Dance*, *First Life*, and *The Coconut Revolution*. Several received major awards or nominations. The material also profiles filmmaker Wayne Coles-Janess
and defines
</item 11>

<item 12>
We Are Poets
We Are Poets is a documentary film directed by Daniel Lucchesi and Alex Ramseyer-Bache.

 It follows six young poets from Leeds Young Authors performance poetry group in Leeds on their visit to the international Poetry Slam Competition in Washington
D.C, United States.

 It premièred at Europe's largest Documentary Film festival - Doc/Fest in Sheffield's Showroom Cinema on 11 June 2011, where it won the coveted Sheffield Youth
Jury Award.
</item 12>

<item 13>
Poetry in Motion (film)
Poetry in Motion is a 1982 Canadian documentary film directed by Ron Mann featuring contemporary North American poetry and music.

 Featured are some of the Black Mountain poets, Beats, minimalist poets, and avant-garde poets.

 It was released in theaters, later being distributed on VHS, LaserDisc, and DVD.

 An extended CD-ROM version was also released.
</item 13>

<item 14>
The End of America (film)
The End of America is a 2008 documentary film directed by Annie Sundberg and Ricki Stern, adapted from Naomi Wolf's 2007 book, "".

 The film analyzes policy changes made during the Bush Administration, and makes the case that these changes threaten American democracy.
</item 14>

<item 15>
The Betrayal – Nerakhoon
The Betrayal — Nerakhoon is a 2008 documentary film directed by Ellen Kuras and Thavisouk Phrasavath.
</item 15>

<item 16>
War/Dance
War/Dance is a 2007 American documentary film written and directed by Sean Fine and Andrea Nix Fine and produced by Shine Global's Susan MacLaury, a professor
at Kean University, and Albie Hecht.

 It was nominated for the 2008 Academy Award for Best Documentary Feature and received the Emmy Award for Best Documentary and Best Cinematography in 2010.
</item 16>

<item 17>
The Shame of a City
The Shame of a City is a 2006 feature-length documentary, which premiered at the Philadelphia Film Festival.

 Filmmaker Tigre Hill chronicles the 2003 Philadelphia mayoral race between Democrat incumbent mayor John Street and Republican challenger Sam Katz.

 Early polls showed Katz with a small lead in this predominantly Democratic city but twenty-seven days before the election, an FBI bug was found in the mayor’s
office.

 The discovery at first seemed like a death knell to the Street campaign and a near certain victory for Katz.

 Yet this prediction was proven wrong when Street and his supporters successfully polarized the campaign by leveling accusations of instituational racial
prejudice and playing on historical skepticism of the Republican-controlled federal government.

 As a result, Street won re-election by a sixteen-point margin.
</item 17>

<item 18>
Beyond This Place (2010 film)
Beyond This Place (2010) is a documentary film directed by Kaleo La Belle, screened at a number of film festivals.

 In it, La Belle reunites with his biological father Cloud Rock La Belle, a charismatic figure who was largely absent from his life.

 The film deals, in a personal and intimate way, with issues of parenting, issues of freedom versus responsibility, and with the aging of the 60's generation.
</item 18>

<item 19>
Race to Nowhere
Race to Nowhere is a 2009 documentary film written by Maimone Attia and directed by Vicki Abeles and Jessica Congdon.
</item 19>

<item 20>
A Summer in the Cage
A Summer in the Cage is a 2007 documentary film about a man's experiences with bipolar disorder.

 The film follows the filmmaker's friend Sam and features an interview with mental health scholar Kay Redfield Jamison.

 It was directed by Benjamin Selkow.

 The documentary debuted on the Sundance Channel in 2007.
</item 20>
=== END ITEM id=4b57964239258ac3 ===

=== ITEM id=935a7e03d107090b ===
Gold sentences and facts:
Sentence 0: Ghost Rider is a song by the protopunk band Suicide appearing on their debut album.
  Fact 0.0: Ghost Rider is a song.
  Fact 0.1: Ghost Rider is a song by the protopunk band Suicide.
  Fact 0.2: Ghost Rider appears on the debut album of the protopunk band Suicide.
Sentence 1:  The song is based on the Marvel Comics character.
  Fact 1.0: The song Ghost Rider is based on the Marvel Comics character.
Sentence 2: Suicide is the debut album from the American rock band Suicide.
  Fact 2.0: The album Suicide is the debut album of the American rock band Suicide.
  Fact 2.1: The band Suicide is an American rock band.
Sentence 3:  It was released in 1977 on Red Star Records and produced by Craig Leon and Marty Thau.
  Fact 3.0: The album Suicide was released in 1977.
  Fact 3.1: The album Suicide was released on Red Star Records.
  Fact 3.2: The album Suicide was produced by Craig Leon.
  Fact 3.3: The album Suicide was produced by Marty Thau.

Retrieved items:
<item 1>
Lex Luthor: Man of Steel
Lex Luthor: Man of Steel (later collected as simply Luthor) is a five-issue monthly American comic book limited series written by Brian Azzarello and
illustrated by Lee Bermejo, which features Superman's nemesis Lex Luthor as the protagonist.
</item 1>

<item 2>
The Aeroplane Flies High
The Aeroplane Flies High is a five-disc box set released by American alternative rock band The Smashing Pumpkins in 1996.

 It contains expanded versions of the five singles from their album "Mellon Collie and the Infinite Sadness" and also included a 44-page booklet with pictures
and writings by the band's lead singer Billy Corgan, as well as lyrics.

 A limited edition release, the box reached number 42 on the "Billboard" charts, and sold 300,000 units (1.5 million discs in all), generating a platinum disc
for the band.

 Originally intended to be limited to 200,000 copies, Virgin Records produced more after the original run sold out due to overwhelming and unexpected demand.

 The album was remastered in 2013 under the supervision of frontman Billy Corgan and reissued on vinyl and as a CD/DVD box set.
</item 2>

<item 3>
Superman: A Tale of Five Cities
Superman og Fredsbomben (translation: Superman and the Peace Bomb) or Superman: A Tale of Five Cities is a large prestige format 48-page graphic novel published
by Danish publisher Interpresse in 1990.

 In celebration of Superman's 50th anniversary in 1988, DC Comics incentived overseas publishers to produce an original story with the Man of Steel.

 Only the Interpresse editors from Denmark attended the call, comic book translator and writer Niels Søndergaard wrote the story featuring Clark Kent and Lois
Lane in a cold war adventure where Superman needs to devise a Lex Luthor plan to control all Nuclear Bombs in Europe.

 The storyline presents the Man of Steel visiting five capitals from northern Europe and Scandinavia: Amsterdam, Copenhagen, Oslo, Stockholm and Helsinki.

 The art and colors are provided by Teddy Kristiansen and the lettering by Rebecca Løwe.

 It was dedicated to danish editors Henning Kure and Ove Høyer, pioneers of the super-heroes comics in Denmark.
</item 3>

<item 4>
Ghost Rider (Suicide song)
Ghost Rider is a song by the protopunk band Suicide appearing on their debut album.

 The song is based on the Marvel Comics character.
</item 4>

<item 5>
Batman vs. Two-Face
Batman vs. Two-Face is an upcoming 2017 American animated direct-to-video superhero film produced by Warner Bros.

 Animation and distributed by Warner Bros.

 Home Entertainment.

 It is a sequel to "".

 It will premiere at the New York Comic Con on October 8, 2017 and will be followed by a digital release on October 10, 2017 and on DVD and Blu-ray on October
17, 2017.

 Based on the 1960s "Batman" TV series, the film stars Adam West (in his final role before his death), Burt Ward and Julie Newmar reprising their roles of
Batman, Robin and Catwoman from the series.

 The film will show a tribute to the late Adam West.

 This could also be the final time Warner Bros.

 Animation would make a 1960s Batman film.
</item 5>

<item 6>
Batman (album)
Batman is the eleventh studio album by American recording artist Prince and the soundtrack album to the 1989 film "Batman".

 It was released on June 20, 1989 by Warner Bros.

 Records.

 As a Warner Bros. stablemate, Prince's involvement in the soundtrack was designed to leverage the media company's contract-bound talent as well as fulfill the
artist's need for a commercial (if not critical) revival.

 The result was yet another multi-platinum successful cross-media enterprise by Warner Bros., in the vein of "Purple Rain".

 The album was No. 1 on the "Billboard" albums chart for six consecutive weeks.

 It has sold over eleven million copies worldwide.

 In 2016, film critic Matt Zoller Seitz praised Prince's songs and music videos for "Batman", more so than the film itself, stating that his songs "suggest a
goofy, perverse, sensuous, somewhat introverted Batman film that so far we've never gotten from anyone", and arguing that Prince's music videos "are more
psychologically perceptive than any of the Batman films."
</item 6>

<item 7>
Kill Your Heroes
"Kill Your Heroes" is a song by American alternative rock band Awolnation.

 It is written by lead singer Aaron Bruno and musician Brian West for the band's debut studio album "Megalithic Symphony", where it appears as the eighth track.

 "Kill Your Heroes" was released as the third and final single from "Megalithic Symphony" and reached the top 20 of the United States "Billboard" Alternative
Songs and Rock Songs charts.
</item 7>

<item 8>
1979 (song)
"1979" is a song by American alternative rock band the Smashing Pumpkins.

 Released in 1996 as the second single from their third studio album, "Mellon Collie and the Infinite Sadness", "1979" was written by frontman Billy Corgan, and
features loops and samples that were uncharacteristic of previous Smashing Pumpkins songs.

 The song was written as a coming of age story by Corgan.

 In the year 1979, Corgan was 12 and this is what he considered his transition into adolescence.

 The song was popular with critics and fans; Allmusic's Amy Hanson called it a "somewhat surprising hit".

 The song was nominated for the Record of the Year and Best Rock Performance by a Duo or Group with Vocal at the 39th Annual Grammy Awards, and won an MTV Video
Music Award for Best Alternative Video.

 In 2012, it was voted the second-best Smashing Pumpkins song by Rolling Stone magazine readers.
</item 8>

<item 9>
Even If It Kills Me
Even if It Kills Me is the third studio album by American rock band Motion City Soundtrack.

 Produced by Ric Ocasek, Adam Schlesinger and Eli Janney, the album was released on September 18, 2007, in the United States by Epitaph Records.

 Motion City Soundtrack, based in Minneapolis, Minnesota, made a breakthrough with their second album, "Commit This to Memory", garnering praise and independent
buzz upon its 2005 release.

 Following the release, the band toured relentlessly over the next two years, during which time frontman Justin Pierre struggled with alcohol and substance
abuse.

 These addictions were infused into the writing process of "Even If Kills Me", which was recorded in early 2007 Stratosphere Studios in Chelsea and the
legendary Electric Lady Studios in Greenwich Village.
</item 9>

<item 10>
Suicide (1977 album)
Suicide is the debut album from the American rock band Suicide.

 It was released in 1977 on Red Star Records and produced by Craig Leon and Marty Thau.

 The album was recorded in four days at Ultima Sound Studios in New York and featured Martin Rev's minimalist electronics and harsh, repetitive rhythms paired
with Alan Vega's rock and roll-inspired vocals and depictions of urban life.
</item 10>

<item 11>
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
</item 11>

<item 12>
It's Superman!
It's Superman!

 is a novel by Tom De Haven based on the comic book superhero Superman.

 It was released on September 15, 2005 in hardcover and August 29, 2006 in paperback.

 The premise tells the tale of Clark Kent's beginnings into becoming Superman, set in the 1930s, where Clark befriends a wrongly convicted photographer named
Willi Berg, and is then taken from Kansas to Hollywood and finally in New York where he meets Lois Lane, fights Lex Luthor, as he debuts in his superhero
persona.

 Despite the setting, this is not about the Golden Age Superman also known as the Superman of Earth-2; as Perry White, the Daily Planet, Lex Luthor's position
and his trademark powers (including flight) are not part of that alternate Earth.

 Rather, it's a Superman period piece set in the 1930s.
</item 12>

<item 13>
Talking Heads: 77
Talking Heads: 77 is the debut album by the American rock band Talking Heads, released in September 1977.

 The single "Psycho Killer" reached No. 92 on the Billboard Hot 100 Chart.

 In 2003, the album was ranked No. 290 on "Rolling Stone" magazine's The 500 Greatest Albums of All Time list.
</item 13>

<item 14>
The Man Who Falls
"The Man Who Falls" is a 1989 comic book story by Dennis O'Neil and Dick Giordano.

 It is an overview of Bruce Wayne's early life, including his parents' murder, his time spent traveling and training throughout the world, and his return to
Gotham City to become Batman.

 Sixteen years later, the story became the structural basis for "Batman Begins", which rebooted the Batman film franchise in 2005.
</item 14>

<item 15>
A Boy in a Man's World
A Boy in a Man's World is the second studio album by Mucky Pup.

 The album was recorded at Nevessa Productions and released in 1989 through Torrid Records and Roadrunner Records.

 The album features a re-recorded version of "U-Stink-But-I-♥-U," which the band had previously won a Bloom County songwriting contest with.

 The band would also shoot their first music video for this song.

 The album also features "Batman", a song based on an urban legend that also contains a snippet of the title theme to the 1966 "Batman" TV.
</item 15>

<item 16>
Muzzle (song)
"Muzzle" is a song by American alternative rock band The Smashing Pumpkins from their third album, "Mellon Collie and the Infinite Sadness".

 It was one of the last songs written by Billy Corgan for "Mellon Collie", with the song's lyrics referring to what Corgan thought the public's perception was
of him at the time.

 It was rumored to be the Smashing Pumpkins fifth and final single from this album, as is evidenced by the fact that a promotional single for the song was
issued to radio stations worldwide.

 However, the song "Thirty-Three" was released as the fifth and final single instead.
</item 16>

<item 17>
Batman: Return of the Joker
Batman: Return of the Joker, known in Japan as Dynamite Batman (ダイナマイトバットマン , Dainamaito Battoman ) , is a 1991 platform video game, the follow-up to Sunsoft's
on the Nintendo Entertainment System.

 Unlike that game, which was based on the 1989 Batman film directed by Tim Burton, "Return of the Joker" is entirely self-contained and based more on the modern
comic book iteration of Batman.

 However, Batman mans the Batmobile from the 1989 film.

 A remake of "Return of the Joker", titled Batman: Revenge of the Joker, was released on the Sega Genesis by Ringler Studios in 1992.

 A Super NES version of "Revenge of the Joker" was in development, but never released.
</item 17>

<item 18>
Panic Stations (album)
Panic Stations is the sixth and final studio album by American rock band Motion City Soundtrack.

 Produced by John Agnello, the album was released on September 18, 2015 by Epitaph Records.

 Following an extended touring cycle in which the group performed several past albums in full, Motion City Soundtrack lost one of its longest-serving members:
drummer Tony Thaxton, who resigned from the group in 2013.

 The band continued to tour with new drummer Claudio Rivera over the ensuing year while writing new material for a sixth album.
</item 18>

<item 19>
Live at Winterland 1978 (Avengers album)
Live at Winterland 1978 is a live album by the Avengers.

 It was released through online music stores on February 16, 2010.

 The album features a recording of their set on January 14, 1978 at the Winterland Ballroom in San Francisco, CA, when they opened for the Sex Pistols on what
would become the Sex Pistols final show, before reuniting years later.

 The Sex Pistols' set has been released on an album of the same name.

 Songs from this album were previously released on a couple 7" bootlegs titled "Penelope" and "Summer of Hate".
</item 19>

<item 20>
Radio Blast
Radio Blast is the fifth E.P. by Chicago-based pop punk band Screeching Weasel.

 The lineup for this single is the same as their 1993 album, Wiggle.

 2000 copies were initially pressed on Underdog Records.

 A later repress came out on burgundy colored vinyl and had a sticker on the sleeve that proclaimed it "not part of the limited edition".

 Both pressings are now out of print, but the two songs from this E.P. can be found on the B-sides and rarities collection, Kill the Musicians.

 The A-side is a vicious attack on the state of rock radio.

 Side B is the sad story of a girl who cannot find love and ends up committing suicide.

 "The Girl Next Door" was covered by Blink-182, which was first released on a 1998 reissue of their first demo album, "Buddha".
</item 20>
=== END ITEM id=935a7e03d107090b ===

=== ITEM id=29fb38902df11ec7 ===
Gold sentences and facts:
Sentence 0: Ford was involved in the Boy Scouts of America , and earned that program 's highest rank , Eagle Scout . He is the only Eagle Scout to have ascended to the U.S. Presidency .
  Fact 0.0: Ford was involved in the Boy Scouts of America.
  Fact 0.1: Ford earned the Boy Scouts of America program's highest rank, Eagle Scout.
  Fact 0.2: Ford is the only Eagle Scout to have ascended to the U.S. Presidency.

Retrieved items:
<item 1>
Gerald Ford
Bush , Peter Dominick , Robert Griffin , Thomas Kuchel , Mel Laird , Bob Mathias , George Murphy , Dick Poff , Chuck Percy , Al Quie , Charlotte Reid , Hugh
Scott , Bill Steiger , John Tower ( 1968 ) Vacant Title next held by Donald Fraser , Scoop Jackson , Mike Mansfield , John McCormack , Patsy Mink , Ed Muskie ,
Bill Proxmire Preceded by Richard Nixon Republican nominee for President of the United States 1976 Succeeded by Ronald Reagan Political offices Preceded by
Spiro Agnew Vice President of the United States 1973 -- 1974 Succeeded by Nelson Rockefeller Preceded by Richard Nixon President of the United States 1974 --
1977 Succeeded by Jimmy Carter Diplomatic posts Preceded by Valéry Giscard d'Estaing Chair of the Group of Seven 1976 Succeeded by James Callaghan Honorary
titles Preceded by Ronald Reagan Oldest living President of the United States 2004 -- 2006 Succeeded by George H.W.
</item 1>

<item 2>
Gerald Ford
That year his biological father , whom Ford described as a `` carefree , well - to - do man who did n't really give a damn about the hopes and dreams of his
firstborn son '' , approached Ford while he was waiting tables in a Grand Rapids restaurant . The two `` maintained a sporadic contact '' until Leslie King ,
Sr. 's death in 1941 . Ford said , `` My stepfather was a magnificent person and my mother equally wonderful . So I could n't have written a better prescription
for a superb family upbringing . '' Eagle Scout Gerald Ford ( circled in red ) in 1929 ; Michigan Governor Fred W. Green at far left , holding hat Ford as a
center on the University of Michigan football team , 1933 Ford was involved in the Boy Scouts of America , and earned that program 's highest rank , Eagle Scout
. He is the only Eagle Scout to have ascended to the U.S. Presidency . Ford attended Grand Rapids South High School , where he was a star athlete and captain of
the football team . In 1930 , he was selected to the All - City team of the Grand Rapids City League .
</item 2>

<item 3>
Gerald Ford
Kennedy ( 1961 -- 1963 ) Lyndon B. Johnson ( 1963 -- 1969 ) Richard Nixon ( 1969 -- 1974 ) Gerald Ford ( 1974 -- 1977 ) Jimmy Carter ( 1977 -- 1981 ) Ronald
Reagan ( 1981 -- 1989 ) George H.W. Bush ( 1989 -- 1993 ) Bill Clinton ( 1993 -- 2001 ) George W. Bush ( 2001 -- 2009 ) Barack Obama ( 2009 -- 2017 ) Donald
Trump ( 2017 -- present ) Presidency timelines Wilson Harding Coolidge Hoover F.D. Roosevelt first 100 days Truman Eisenhower Kennedy L.B. Johnson Nixon Ford
Carter Reagan G.H.W. Bush Clinton G.W.
</item 3>

<item 4>
Gerald Ford
Immediately after taking the oath of office in the East Room of the White House , he spoke to the assembled audience in a speech broadcast live to the nation .
Ford noted the peculiarity of his position : `` I am acutely aware that you have not elected me as your president by your ballots , and so I ask you to confirm
me as your president with your prayers . '' He went on to state : Ford and his golden retriever , Liberty , in the Oval Office , 1974 I have not sought this
enormous responsibility , but I will not shirk it . Those who nominated and confirmed me as Vice President were my friends and are my friends . They were of
both parties , elected by all the people and acting under the Constitution in their name . It is only fitting then that I should pledge to them and to you that
I will be the President of all the people . He also stated : My fellow Americans , our long national nightmare is over . Our Constitution works ; our great
Republic is a government of laws and not of men . Here , the people rule .
</item 4>

<item 5>
President of the United States
Boy Scouts of America . Retrieved November 9 , 2017 . Jump up ^ Grier , Peter ( April 25 , 2011 ) . `` The ( not so ) secret history of the White House Easter
Egg Roll '' . The Christian Science Monitor . Archived from the original on July 30 , 2012 . Retrieved July 30 , 2012 . Jump up ^ Hesse , Monica ( November 21 ,
2007 ) . `` Turkey Pardons , The Stuffing of Historic Legend '' . The Washington Post . Retrieved May 14 , 2011 . Jump up ^ Gibbs , Nancy ( November 13 , 2008 )
. `` How Presidents Pass The Torch '' . Time . Retrieved May 6 , 2011 . Jump up ^ Dorning , Mike ( January 22 , 2009 ) . `` A note from Bush starts morning in
the Oval Office '' . Chicago Tribune . Archived from the original on December 28 , 2011 . Retrieved May 6 , 2011 .
</item 5>

<item 6>
Gerald Ford
: Zable 1988 : Not presented 1989 : Ebert 1990 : Reagan 1991 : Gibson 1992 : Kemp 1993 : Alexander 1994 : Johnson 1995 : Mathias 1996 : Wooden 1997 : Payne 1998
: Dole 1999 : Richardson 2000 : Staubach 2001 : Cohen 2002 : Shriver 2003 : de Varona 2004 : Page 2005 : Ride 2006 : Kraft 2007 : Tagliabue 2008 : Glenn 2009 :
Albright 2010 : Mitchell 2011 : Dunwoody 2012 : Allen 2013 : Dungy 2014 : Mills 2015 : Jackson 2016 : Ueberroth 2017 : Brooke - Marciniak National Football
Foundation Gold Medal winners 1958 : Dwight D. Eisenhower 1959 : Douglas MacArthur 1960 : Herbert Hoover & Amos Alonzo Stagg 1961 : John F. Kennedy 1962 : Byron
`` Whizzer '' White 1963 : Roger Q. Blough 1964 : Donold B.
</item 6>

<item 7>
Gerald Ford
In October 1990 , Ford appeared in Gettysburg , Pennsylvania with Bob Hope to commemorate the centennial anniversary of the birth of former President Dwight D.
Eisenhower , where the two unveiled a plague with the signatures of each living former president . In April 1991 , Ford joined former presidents Richard Nixon ,
Ronald Reagan , and Jimmy Carter , in supporting the Brady Bill . Three years later , he wrote to the U.S. House of Representatives , along with Carter and
Reagan , in support of the assault weapons ban . At the 1992 Republican National Convention , Ford compared the election cycle to his 1976 loss to Carter and
urged attention be paid to electing a Republican Congress : `` If it 's change you want on Nov. 3 , my friends , the place to start is not at the White House
but in the United States ' Capitol . Congress , as every school child knows , has the power of the purse . For nearly 40 years , Democratic majorities have held
to the time - tested New Deal formula , tax and tax , spend and spend , elect and elect . ''
</item 7>

<item 8>
Gerald Ford
Legacy of Honor : The Values and Influence of America 's Eagle Scouts . New York : St. Martin 's Press . pp. 12 -- 13 and 87 . ISBN 0 - 312 - 36653 - 1 .
Retrieved December 29 , 2006 . Jump up ^ `` Investigatory Records on Gerald Ford , Applicant for a Commission '' ( PDF ) . Gerald R. Ford Presidential Library .
December 30 , 1941 . Retrieved November 18 , 2010 . Jump up ^ Wertheimer , Linda ( December 27 , 2006 ) . `` Special Report : Former President Gerald Ford Dies
; Sought to Heal Nation Disillusioned by Watergate Scandal '' . National Public Radio . Retrieved April 26 , 2009 . Jump up ^ Perry , Will ( 1974 ) . `` No
Cheers From the Alumni '' . The Wolverines : A Story of Michigan Football ( PDF ) . Huntsville , Alabama : The Strode Publishers . pp. 150 -- 152 . ISBN 0 -
87397 - 055 - 1 .
</item 8>

<item 9>
President of the United States
Harry S. Truman , president when this term limit came into force , was exempted from its limitations , and briefly sought a second full term -- to which he
would have otherwise inelegible for election to , as he had been president for more than two years of Roosevelt 's fourth term -- before he withdrew from the
1952 election . Since the amendment 's adoption , five presidents have served two full terms : Dwight D. Eisenhower , Ronald Reagan , Bill Clinton , George W.
Bush , and Barack Obama . Both Jimmy Carter and George H.W. Bush sought a second term , but were defeated . Richard Nixon was elected to a second term , but
resigned before completing it . Lyndon B. Johnson , having held the presidency for one full term in addition to only 14 months of John F. Kennedy 's unexpired
term , was eligible for a second full term in 1968 , but withdrew from Democratic Primary . Additionally , Gerald Ford , who served out the last two years and
five months of Nixon 's second term , sought a full term , but was defeated by Jimmy Carter in the 1976 election .
</item 9>

<item 10>
Gerald Ford
An incident in 1975 , when he tripped while exiting Air Force One in Austria , was famously and repeatedly parodied by Chevy Chase , cementing Ford 's image as
a klutz . Pieces of Ford 's common Everyman image have also been attributed to Ford 's inevitable comparison to Nixon , as well as his perceived Midwestern
stodginess and self - deprecation . Civic and fraternal organizations ( edit ) Ford was a member of several civic organizations , including the Junior Chamber
of Commerce ( Jaycees ) , American Legion , AMVETS , Benevolent and Protective Order of Elks , Sons of the Revolution , and Veterans of Foreign Wars .
Freemasonry ( edit ) Ford was initiated into Freemasonry on September 30 , 1949 . He later said in 1975 , `` When I took my obligation as a master mason --
incidentally , with my three younger brothers -- I recalled the value my own father attached to that order . But I had no idea that I would ever be added to the
company of the Father of our Country and 12 other members of the order who also served as Presidents of the United States . ''
</item 10>

<item 11>
Gerald Ford
Ford carried 27 states versus 23 carried by Carter . Had Ford won the election , the provisions of the 22nd Amendment would have disqualified him from running
in 1980 , because he had served more than two years of Nixon 's remaining term . Post-presidency ( 1977 -- 2006 ) ( edit ) Activity ( edit ) The Nixon pardon
controversy eventually subsided . Ford 's successor , Jimmy Carter , opened his 1977 inaugural address by praising the outgoing President , saying , `` For
myself and for our Nation , I want to thank my predecessor for all he has done to heal our land . '' Ford remained relatively active in the years after his
presidency . He continued to make appearances at events of historical and ceremonial significance to the nation , such as presidential inaugurals and memorial
services . In January 1977 , he became the president of Eisenhower Fellowships in Philadelphia , then served as the chairman of its board of trustees from 1980
to 1986 .
</item 11>

<item 12>
President of the United States
Jump up ^ `` Obama signs protection bill for former presidents '' . The Washington Times . January 10 , 2013 . Retrieved August 14 , 2013 . Jump up ^ `` Shock
and Anger Flash Throughout the United States '' . Associated Press . March 31 , 1981 . Retrieved March 11 , 2011 . Jump up ^ `` Four Presidents '' . Reagan
Presidential Library , National Archives and Records Administration . Retrieved April 3 , 2011 . Jump up ^ `` Biography of Richard M. Nixon '' .
obamawhitehouse.archives.gov . , The White House . Jump up ^ 44 U.S.C. § 2112 Further reading Balogh , Brian and Bruce J. Schulman , eds . Recapturing the Oval
Office : New Historical Approaches to the American Presidency ( Cornell University Press , 2015 ) , 311 pp . Bumiller , Elisabeth ( January 2009 ) . `` Inside
the Presidency '' . National Geographic . 215 ( 1 ) : 130 -- 149 . Couch , Ernie .
</item 12>

<item 13>
President of the United States
Educational site on the American presidency `` Presidents ' Occupations '' . Retrieved August 20 , 2007 . Listing of every president 's occupations before and
after becoming the commander in chief `` The Masonic Presidents Tour '' . The Masonic Library and Museum of Pennsylvania . Archived from the original on October
12 , 2014 . Retrieved October 7 , 2005 . Brief histories of the Masonic careers of presidents who were members of the Freemasons `` The Presidents '' . American
Experience . Retrieved March 4 , 2007 . PBS site on the American presidency Presidents of the United States : Resource Guides from the Library of Congress
Shapell Manuscript Foundation . Images of documents written by U.S.
</item 13>

<item 14>
President of the United States
For example , Franklin Delano Roosevelt convened a special session of Congress immediately after the December 7 , 1941 , Japanese sneak attack on Pearl Harbor
and asked for a declaration of war . Ceremonial roles President Woodrow Wilson throws out the ceremonial first ball on Opening Day , 1916 As head of state , the
president can fulfill traditions established by previous presidents . William Howard Taft started the tradition of throwing out the ceremonial first pitch in
1910 at Griffith Stadium , Washington , D.C. , on the Washington Senators ' Opening Day . Every president since Taft , except for Jimmy Carter , threw out at
least one ceremonial first ball or pitch for Opening Day , the All - Star Game , or the World Series , usually with much fanfare . The President of the United
States has served as the honorary president of the Boy Scouts of America since the founding of the organization . Other presidential traditions are associated
with American holidays . Rutherford B. Hayes began in 1878 the first White House egg rolling for local children .
</item 14>

<item 15>
Gerald Ford
Ford was made a 33 ° Scottish Rite Mason on September 26 , 1962 . In April 1975 , Ford was elected by a unanimous vote Honorary Grand Master of the
International Supreme Council , Order of DeMolay , a position in which he served until January 1977 . Ford received the degrees of York Rite Masonry ( Chapter
and Council degrees ) in a special ceremony in the Oval Office on January 11 , 1977 , during his term as President of the United States . Honors ( edit ) Ford
honored on U.S Postage , issue of 2007 Ford received the Distinguished Eagle Scout Award in May 1970 , as well as the Silver Buffalo Award , from the Boy Scouts
of America . In 1974 , he also received the highest distinction of the Scout Association of Japan , the Golden Pheasant Award . In 1985 , he received the 1985
Old Tom Morris Award from the Golf Course Superintendents Association of America , GCSAA 's highest honor . In 1992 , the U.S. Navy Memorial Foundation awarded
Ford its Lone Sailor Award for his naval service and his subsequent government service .
</item 15>

<item 16>
Gerald Ford
Ford was the only person to hold the presidential office without being elected as either president or vice-president . The choice of Ford to fulfill Spiro Agnew
's vacated role as vice president was based on Ford 's reputation for openness and honesty . `` In all the years I sat in the House , I never knew Mr. Ford to
make a dishonest statement nor a statement part - true and part - false . He never attempted to shade a statement , and I never heard him utter an unkind word ,
'' said Martha Griffiths . The trust the American people had in him was rapidly and severely tarnished by his pardon of Nixon . Nonetheless , many grant in
hindsight that he had respectably discharged with considerable dignity a great responsibility that he had not sought . His subsequent loss to Carter in 1976 has
come to be seen as an honorable sacrifice he made for the nation . In spite of his athletic record and remarkable career accomplishments , Ford acquired a
reputation as a clumsy , likable , and simple - minded Everyman .
</item 16>

<item 17>
President of the United States
Selection process George Washington , the first president of the United States Eligibility Article II , Section 1 , Clause 5 of the Constitution sets the
following qualifications for holding the presidency : be a natural - born citizen of the United States ; be at least thirty - five years old ; be a resident in
the United States for at least fourteen years . A person who meets the above qualifications is still disqualified from holding the office of president under any
of the following conditions : Under the Twenty - second Amendment , no person can be elected president more than twice . The amendment also specifies that if
any eligible person serves as president or acting president for more than two years of a term for which some other eligible person was elected president , the
former can only be elected president once . Scholars disagree over whether a person precluded by the Twenty - second Amendment to being elected president is
also precluded from being vice president . Under Article I , Section 3 , Clause 7 , upon conviction in impeachment cases , the Senate has the option of
disqualifying convicted individuals from holding federal office , including that of president .
</item 17>

<item 18>
Gerald Ford
After the service , Ford was interred at his Presidential Museum in Grand Rapids , Michigan . Citizens lining outside of the Gerald R. Ford Presidential Museum
in Grand Rapids , Michigan during a public visitation of Ford . Scouting was so important to Ford that his family asked that Scouts participate in his funeral .
A few selected Scouts served as ushers inside the National Cathedral . About 400 Eagle Scouts were part of the funeral procession , where they formed an honor
guard as the casket went by in front of the museum . Ford selected the song to be played during his funeral procession at the U.S. Capitol . After his death in
December 2006 , the University of Michigan Marching Band played the school 's fight song for him one final time , for his last ride from the Gerald R. Ford
Airport in Grand Rapids , Michigan . The State of Michigan commissioned and submitted a statue of Ford to the National Statuary Hall Collection , replacing
Zachariah Chandler . It was unveiled on May 3 , 2011 in the Capitol Rotunda . On the proper right side is inscribed a quotation from a tribute by Thomas P.
</item 18>

<item 19>
President of the United States
Images of documents written by U.S. presidents Presidents of the United States ( list ) George Washington ( 1789 -- 1797 ) John Adams ( 1797 -- 1801 ) Thomas
Jefferson ( 1801 -- 1809 ) James Madison ( 1809 -- 1817 ) James Monroe ( 1817 -- 1825 ) John Quincy Adams ( 1825 -- 1829 ) Andrew Jackson ( 1829 -- 1837 )
Martin Van Buren ( 1837 -- 1841 ) William Henry Harrison ( 1841 ) John Tyler ( 1841 -- 1845 ) James K. Polk ( 1845 -- 1849 ) Zachary Taylor ( 1849 -- 1850 )
Millard Fillmore ( 1850 -- 1853 ) Franklin Pierce ( 1853 -- 1857 ) James Buchanan ( 1857 -- 1861 ) Abraham Lincoln ( 1861 -- 1865 ) Andrew Johnson ( 1865 --
1869 ) Ulysses S. Grant ( 1869 -- 1877 ) Rutherford B. Hayes ( 1877 -- 1881 ) James A.
</item 19>

<item 20>
President of the United States
Those who supported the Washington administration were referred to as `` pro-administration '' and would eventually form the Federalist Party , while those in
opposition joined the emerging Democratic - Republican Party . Greatly concerned about the very real capacity of political parties to destroy the fragile unity
holding the nation together , Washington remained unaffiliated with any political faction or party throughout his eight - year presidency . He was , and remains
, the only U.S. president never to be affiliated with a political party . Since George Washington , 43 persons have been sworn into the office of president ,
and each has been affiliated with a political party at the time of assuming office . The number of presidents per political party are : 19 with the Republican
Party -- Chester A. Arthur , George H.W. Bush , George W. Bush , Calvin Coolidge , Dwight D. Eisenhower , Gerald Ford , James A. Garfield , Ulysses S. Grant ,
Warren G. Harding , Benjamin Harrison , Rutherford B. Hayes , Herbert Hoover , Abraham Lincoln , William McKinley , Richard Nixon , Ronald Reagan , Theodore
Roosevelt , William Howard Taft , and Donald Trump 15 with the Democratic Party -- James Buchanan , Jimmy Carter ,
</item 20>
=== END ITEM id=29fb38902df11ec7 ===

=== ITEM id=e965113faf61b79a ===
Gold sentences and facts:
Sentence 0:  It consists of a duet featuring vocalists Dave Hemingway and Briana Corrigan.
  Fact 0.0: The described act consists of a duet.
  Fact 0.1: Dave Hemingway is a vocalist featured in the duet.
  Fact 0.2: Briana Corrigan is a vocalist featured in the duet.
Sentence 1: Briana Corrigan (born 30 May 1965) is a Northern Irish singer.
  Fact 1.0: Briana Corrigan was born on 30 May 1965.
  Fact 1.1: Briana Corrigan is a Northern Irish singer.

Retrieved items:
<item 1>
Last Time Around
Last Time Around is the third and final album by folk rock band Buffalo Springfield.

 Released 1968, it featured Neil Young, Stephen Stills, Richie Furay, Dewey Martin, Bruce Palmer, and Jim Messina, who also worked as producer and a recording
engineer.
</item 1>

<item 2>
Late Night Final
Late Night Final is the second studio album (and first full-length album after the mini-album "Richard Hawley" released six months earlier) from musician
Richard Hawley, released in the UK in October 2001 by Setanta Records.

 Named after the cry of vendors selling the "Sheffield Star" evening newspaper on the streets of his home city, it was released to positive reviews.

 A single, "Baby, You're My Light" was released from the album in February 2002, reaching #81 in the UK singles chart.
</item 2>

<item 3>
Houston (Means I'm One Day Closer to You)
"Houston (Means I'm One Day Closer to You)" is a song written by Larry Gatlin and recorded by American country music group Larry Gatlin & the Gatlin Brothers
Band.

 It was released in September 1983 as the first single from the album ""Greatest Hits Vol.

 II"" then included to first track of ""Not Guilty"" (1984).

 "Houston (Means I'm One Day Closer to You)" was the group's third and last number one on the country chart.

 The single went to number one for two weeks and spent a total of fifteen weeks on the country chart.
</item 3>

<item 4>
Just a Little Time
Just a Little Time is an album by Lynsey de Paul.

 It was originally released in 30 September 1994 on the Music Deluxe (catalogue number MSCD9) label but has since been released on the Tring International PLC
label (catalogue number JHD128) and on Arc Records/The Magic Collection (Catalogue number MEC 949080).

 All of the songs on the album are written or co-written by de Paul.

 The songs "Sugar Me", Getting a Drag", "Storm in a Teacup and "Dancing on a Saturday Night" are radical re-recordings of her earlier hits performed in an
updated and uptempo fashion.

 "Won't Somebody Dance with Me" is still performed as a ballad, but has been updated and extended with an extra refrain.

 Never before released songs on the album include the ballads "Words Don't Mean A Thing" and title track "Just a Little Time" as well as the more uptempo
"Instant Love" and "Now & Then".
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
Breathing Your Love
"Breathing Your Love" is a song by the Swedish singer Darin featuring vocals by singer Kat DeLuna and the first single from "Flashback".

 The song co-written by Darin with RedOne, Bilal Hajji and Novel was released to radio stations and as a digital download in Sweden on 8 October 2008.

 The single was released in Finland and is also the first single from Darin to be released in the United Kingdom in January 2010.

 In October 2009 Swedish astronaut Christer Fuglesang took 2 copies of the single into space with him, as his daughter is a Darin fan, a photo of the disc can
be seen with earth in the distance can be found on the official Darin website.
</item 6>

<item 7>
He Will Have His Way
He Will Have His Way is a compilation album featuring male Australian and New Zealand musicians performing songs written by Neil Finn and Tim Finn (The Finn
Brothers), who are best known as members of Split Enz and Crowded House.

 It was released on 12 November 2010 and is a sequel to "She Will Have Her Way", a 2005 album featuring female Australian and New Zealand musicians.

 The two albums were later released together with extra tracks as the double CD "They Will Have Their Way".
</item 7>

<item 8>
Lady's Bridge (album)
Lady's Bridge is the fifth studio album from musician Richard Hawley, released on 20 August 2007 in the UK and on 9 October 2007 in the US.

 The album follows his 2005 Mercury Music Prize-nominated album "Coles Corner".

 It is named after the landmark location of Lady's Bridge in Hawley's hometown of Sheffield, an old bridge over the River Don that historically connected the
rich and poor parts of the town.

 Hawley told "Uncut" magazine that "the title is a metaphor too; it's about leaving the past behind".

 The cover features a photograph, taken by Martin Parr, of Hawley and his guitar at the Club 60 music venue in Sheffield as a tribute to his father Dave who had
died of lung cancer earlier that year: Dave Hawley had been a blues guitarist at the club in his youth, playing alongside Muddy Waters and John Lee Hooker.
</item 8>

<item 9>
Quiet in Heaven/Song of Liberty
"Quiet in Heaven"/"Song of Liberty" is a double A-side single, and is the only official release, by Faith No Man (stylised as Faith•No Man•), before the
majority of their members quit and formed Faith No More.

 The songs have not appeared in any of the band's compilation albums and have not been performed live since Mike Morris left the band.
</item 9>

<item 10>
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
</item 10>

<item 11>
Takes a Little Time (Amy Grant song)
"Takes a Little Time" was a maxi-single released in 1997 (see 1997 in music) to promote Amy Grant's album "Behind the Eyes", which was also released that year.

 "Takes a Little Time" included two songs from "Behind the Eyes", as well as a new version of Grant's 1982 Christian radio hit, "El Shaddai".

 The maxi-single was also an enhanced CD (ECD), meaning it had a video that consumers could watch when they put it in their home computer.

 The ECD portion of the CD contained a live acoustic version of the song After the Fire, which Grant later released on her 2003 album "Simple Things"; Grant
stated on Oprah that she had written the song for her mother.
</item 11>

<item 12>
A Little Time
"A Little Time" is a song by The Beautiful South, and is the band's only single to reach number 1 in the UK Singles Chart.

 It consists of a duet featuring vocalists Dave Hemingway and Briana Corrigan.
</item 12>

<item 13>
Range Life (song)
The single was not commercially released in the USA; it was issued by the band's UK label at the time, Big Cat.

 Both B-sides are outtakes from the "Crooked Rain, Crooked Rain" sessions and are included on the 2004 of that album.

 This song was one of many to be included in the group's greatest hits album "".
</item 13>

<item 14>
Come from the Heart
"Come from the Heart" is a country music song written by Richard Leigh and Susanna Clark and published in 1987.

 It is most known through the 1989 single by Kathy Mattea, released in conjunction with her album "Willow in the Wind", though the song was first recorded and
released on the 1987 Don Williams album "Traces" and also released in 1988 by Clark's husband on his album "Old Friends".
</item 14>

<item 15>
Dave Hemingway
Dave Hemingway (born David Robert Hemingway, 20 September 1960) is an English musician and songwriter, and was a vocalist for the Hull-based band The Beautiful
South until they disbanded in 2007.

 Previously he had been a member of The Housemartins.
</item 15>

<item 16>
The entries cover albums and songs across pop, dance, and rock: Marc Lavoine’s successful 2005 album *L’Heure d’été*; Axelle Red’s 1993 signature hit
“Sensualité”; Lynsey de Paul’s 1994 album *Just a Little Time*, mixing re-recorded hits and new songs; Total Contrast’s 1985 U.S. dance-chart No. 1 “Takes a
Little Time”; Amy Grant’s 1997
</item 16>

<item 17>
Howard Jones’s 1996 *Live Acoustic America* captures a sold-out Los Angeles show from a worldwide tour, featuring pared-back hits, album tracks, “Come
Together,” and percussionist Carol Steele. Jerry Garcia (1942–1995), Grateful Dead guitarist and vocalist, composed “Sugaree” with Robert Hunter for his 1972
solo album. *Garcia Plays Dylan* compiles 1973–95 live Dylan covers. Bluegrass musician Sandy Rothman
</item 17>

<item 18>
The Time Is Now (John Cena song)
"The Time Is Now" is a song by professional wrestler, actor, and hip hop musician John Cena.

 It is the current entrance theme Cena uses as he makes his entrance to the ring.

 Currently wrestling for WWE, Cena recorded the song in 2005 for his debut studio album, "You Can't See Me".
</item 18>

<item 19>
Takes a Little Time (Total Contrast song)
"Takes a Little Time" is a 1985 dance hit by British, techno-soul, duo, Total Contrast.

 Their debut American release went to number one on the U.S. dance chart for one week.

 "Takes a Little Time" did not make the Hot 100 but, peaked at number eighty on the R&B singles chart.
</item 19>

<item 20>
Road to Nowhere
"Road to Nowhere" is a rock song written by David Byrne for the 1985 Talking Heads album "Little Creatures."

 It also appeared on "Best of Talking Heads", "", the "Once in a Lifetime" box set and the "Brick" box set.

 The song was released as a single in 1985 and reached number 25 on the Billboard Mainstream Rock Tracks and number 6 in the British, German and South African
singles charts.

 It also made number 8 on the Dutch Top 40.
</item 20>
=== END ITEM id=e965113faf61b79a ===
