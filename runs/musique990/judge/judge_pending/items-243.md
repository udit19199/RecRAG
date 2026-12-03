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

This file has 1 items.

=== ITEM id=5f651d1c557b3041 ===
Gold sentences and facts:
Sentence 0: Be the One is the second studio album by Jackie Jackson, released on September 9, 1989. The musicians included Paul Jackson, Jr., Jeff Lorber, Robert Brookins and Gerald Albright.
  Fact 0.0: Be the One is the second studio album by Jackie Jackson.
  Fact 0.1: Be the One was released on September 9, 1989.
  Fact 0.2: The musicians on Be the One included Paul Jackson, Jr.
  Fact 0.3: The musicians on Be the One included Jeff Lorber.
  Fact 0.4: The musicians on Be the One included Robert Brookins.
  Fact 0.5: The musicians on Be the One included Gerald Albright.
Sentence 1: Jackie Jackson is the self-titled debut album from Jackie Jackson, the eldest member of The Jackson 5, released on Motown Records. It was arranged by Eddy Manson, Gene Page and The Corporation.
  Fact 1.0: Jackie Jackson is the self-titled debut album by Jackie Jackson.
  Fact 1.1: Jackie Jackson, the artist of the self-titled album, is the eldest member of The Jackson 5.
  Fact 1.2: The Jackie Jackson album was released on Motown Records.
  Fact 1.3: The Jackie Jackson album was arranged by Eddy Manson.
  Fact 1.4: The Jackie Jackson album was arranged by Gene Page.
  Fact 1.5: The Jackie Jackson album was arranged by The Corporation.

Retrieved items:
<item 1>
I Think I Love You
``I Think I Love You ''is a song composed by songwriter Tony Romeo in 1970. It was released as the debut single by The Partridge Family pop group, featuring
David Cassidy on lead vocals and Shirley Jones on background vocals. The Partridge Family version was a number - one hit on the Billboard Hot 100 in November
1970. The alternative rock band Voice of the Beehive scored a hit cover version of their own in 1991. There have also been many other cover versions of this
song, most notably, Perry Como, Kaci, Katie Cassidy, Paul Westerberg, Constantine Maroulis, and the new In Search of the Partridge Family cast on VH1.
</item 1>

<item 2>
Shelby Corcoran
Shelby Corcoran is a recurring fictional character from the Fox musical comedy-drama series "Glee". Portrayed by actress Idina Menzel, Shelby was introduced in
the fourteenth episode of the show as the coach of Vocal Adrenaline, a rival show choir to New Directions, the show's primary musical group. Fans had lobbied
for Menzel to be cast as Rachel Berry's (Lea Michele) biological mother, due to the strong physical resemblance between Menzel and Michele. After it is revealed
that Shelby is, in fact, Rachel's biological mother, Shelby discloses that she had signed a contract that stated that she could not seek out her daughter until
she was eighteen. She tells Rachel that instead of trying to act like mother and daughter, they should just be grateful that they have met, and maintain their
distance.
</item 2>

<item 3>
Where Will I Be Now
"Where Will I Be Now" is a pop single by the Bay City Rollers. It was the first of three singles released from their 1978 album "Strangers in the Wind". The
tune, written by British songwriter Chris East and featuring a lead vocal by Les McKeown, is an uptempo song with a heavily-orchestrated disco-style
arrangement. It was released as a 7" vinyl single in Japan, Germany, and the United States.
</item 3>

<item 4>
Beyoncé
Beyoncé's music is generally R&B, but she also incorporates pop, soul and funk into her songs. 4 demonstrated Beyoncé's exploration of 90s-style R&B, as well as
further use of soul and hip hop than compared to previous releases. While she almost exclusively releases English songs, Beyoncé recorded several Spanish songs
for Irreemplazable (re-recordings of songs from B'Day for a Spanish-language audience), and the re-release of B'Day. To record these, Beyoncé was coached
phonetically by American record producer Rudy Perez.
</item 4>

<item 5>
Destiny's Child
Destiny's Child was an American girl group whose final and best - known line - up comprised Beyoncé Knowles, Kelly Rowland, and Michelle Williams. Formed in
1997 in Houston, Texas, Destiny's Child members began their musical career as Girl's Tyme, formed in 1990, comprising Knowles, Rowland, LaTavia Roberson, and
LeToya Luckett among others. After years of limited success, the quartet were signed in 1997 to Columbia Records and Music World Entertainment as Destiny's
Child. Destiny's Child was launched into mainstream recognition following the release of their best - selling second album, The Writing's on the Wall (1999),
which contained the number - one singles ``Bills, Bills, Bills ''and`` Say My Name''. Despite critical and commercial success, the group was plagued by internal
conflict and legal turmoil, as Roberson and Luckett attempted to split from the group's manager Mathew Knowles, citing favoritism of Knowles and Rowland.
</item 5>

<item 6>
Holding Out for a Hero
Japanese singer Miki Asakura recorded the song in Japanese as ヒーロー HOLDING OUT FOR A HERO in 1984. Elizabeth Daily recorded the song as the series theme song to
the TV series Cover Up. Jennifer Saunders recorded the song for the 2004 film Shrek 2. It was also featured on the associated soundtrack. Frou Frou also
recorded an alternatively tuned version of the song for Shrek 2 which appears during the film credits and in the soundtrack. American Post-Hardcore band Emery
also did a cover for the 2005 Fearless Records compilation Punk Goes 80's. Ella Mae Bowen recorded a country version of the song which appeared on the
soundtrack to the 2011 remake of Footloose.
</item 6>

<item 7>
One-Trick Pony (album)
One-Trick Pony, Paul Simon's fifth solo studio album, was released in 1980. It was Simon's first album for Warner Bros. Records, and his first new studio album
since 1975's "Still Crazy After All These Years." His back catalog from Columbia Records would also move to Warner Bros. as a result of his signing with the
label.
</item 7>

<item 8>
...Baby One More Time (song)
It has been featured on all of her greatest hits and other compilation albums.
</item 8>

<item 9>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 9>

<item 10>
...Baby One More Time (song)
"...Baby One More Time" was released on October 23, 1998 through Jive Records. It reached number one in at least 18 countries, including the United Kingdom,
where it earned double-platinum certification from the British Phonographic Industry (BPI) and became the country's best-selling song of 1999. The song is one
of the best-selling singles of all time, with over 10 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as a student
from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The music
video was later referenced in the music video of "If U Seek Amy" (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit while
wearing pink ribbons in her hair. In 2010, the music video for "...Baby One More Time" was voted the third most influential video in the history of pop music,
in a poll held by Jam!. In 2011, "...Baby One More Time" was voted by Billboard to be the best music video of the 1990s.
</item 10>

<item 11>
Uncanny Alliance
Uncanny Alliance was an American house music duo. They consisted of the producer, Brinsley Evans, and the female vocalist E.V. Mystique, who were both from New
York.
</item 11>

<item 12>
In Real Life (band)
The 10 - episode season began with 30 young male vocalists competing to become a member of the new five - piece boy band. Each week, the boys would rotate into
different groups and perform, at the end, the ``architects ''would put either two or three boys up for elimination and through live voting, a boy would be saved
by America. At the end of the season, the final five remaining boys would form the boy band and receive a recording contract with Hollywood Records After a 24 -
hour voting period the week before, it was announced at the final live show on August 24, 2017 that Tutton, Perez, Ramos, Calderon, and Conor were the winning
members and formed In Real Life. There, they premiered their debut single,`` Eyes Closed''. In Real Life performed live on Total Request Live in November 2017,
Good Morning America in December 2017, on Live with Kelly and Ryan and Jimmy Kimmel Live in February 2018, and performed ``How Badly ''on Despierta América in
April 2018. In 2018, the band released the singles`` Tattoo (How 'Bout You)'' and ``How Badly ''.
</item 12>

<item 13>
The One (video)
Michael Jackson The One is the DVD release of a CBS special that aired in January 2004. Released by Epic Records, it includes interviews with other celebrities
about Jackson's influence on music and pop culture, and also contains clips from Jackson's previous music videos. It was certified Gold in the US five months
after release, with shipments amassing 50,000 units by that point. The certification body of the US—the RIAA—recognizes the DVD as an official Michael Jackson
production. It was also released on Video CD format, in several Asian countries such as India and Thailand.
</item 13>

<item 14>
The Hundred in the Hands
The Hundred in the Hands (sometimes abbreviated as THITH) is an American electronic music duo from Brooklyn, New York City, formed in 2008. The band consists of
Eleanore Everdell (vocals, keyboards) and Jason Friedman (guitar, programming). The band was named after the phrase the Lakota Nation gave to the 1866 Fetterman
Fight in Wyoming, in which Crazy Horse led his warriors to a victory that resulted in the death of 100 enemies.
</item 14>

<item 15>
Pitch Perfect 3
The yacht belongs to Fergus, who is using the Bellas as a means to get Amy to come for him. Amy and Beca hear of the kidnapping and decide to rescue the Bellas.
Beca distracts Fergus by having the Bellas perform ``Toxic ''for him and two of his men, just as Amy sets the yacht to explode. The Bellas escape the yacht just
before it blows. Fergus survives the explosion and is arrested for his crimes.
</item 15>

<item 16>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 16>

<item 17>
Unexploded
Unexploded is the name of a one-man rock band as well as the alias of its singer-songwriter member. Founded in 2002, Unexploded was asked to perform at several
festivals in 2004, but settled for releases on 2 compilations; one in Japan on Stargate Recordings Antenna Volume One in company with amongst others Bill
Laswell.
</item 17>

<item 18>
Legally Blonde: The Musical – The Search for Elle Woods
The winner of the show, Bailey Hanks, in addition to being cast in the role, was given the opportunity to record her own single of the musical's first - act
closer, ``So Much Better ''. The show concluded on July 21, 2008. Autumn Hurlbert was the runner up. She served as Hanks' understudy and performed in the
ensemble of the show (replacing Becky Gulsvig who left to join the tour). Bundy's last performance in the musical was on July 20, 2008. Hanks began performances
on July 23, 2008 and remained with the show until it closed on October 19, 2008.
</item 18>

<item 19>
Just One Last Time
"Just One Last Time" is a song performed by French DJ and music producer David Guetta, featuring vocals from Swedish vocal duo Taped Rai. The track was released
as the second single from the re-release of "Nothing but the Beat", 2.0, and serves as the album's eighth single overall. The song was released via digital
download on November 15, 2012, and was released as a CD single on February 8, 2013. The song is used as the theme song for the film "A Good Day to Die Hard"
(2013).
</item 19>

<item 20>
All That Echoes
All That Echoes is the sixth studio album by American singer-songwriter Josh Groban, produced by Rob Cavallo. The album debuted at number one on the "Billboard"
200, selling 145,000 copies in its first week. The album has sold 532,000 copies in the United States as of April 2015.
</item 20>

<item 21>
Super Bowl XLVII halftime show
The Super Bowl XLVII halftime show occurred on February 3, 2013 at the Mercedes - Benz Superdome in New Orleans as part of Super Bowl XLVII and featured
American entertainer Beyoncé with special guests Kelly Rowland and Michelle Williams from Destiny's Child. The show was produced by Ricky Kirshner and directed
by Hamish Hamilton. It received acclaim from music critics who commented that Beyoncé once more proved her abilities during live performances. It became the
then second most watched show in Super Bowl history by garnering 110.8 million viewers. The performance, and the stadium blackout that followed, generated more
than 299,000 tweets per minute, making it the then second most tweeted moment in the history of Twitter. This would be the first Pepsi sponsored halftime show
since Prince's performance in Super Bowl XLI.
</item 21>

<item 22>
Ex on the Beach (British series 9)
The ninth series of Ex on the Beach, a British television programme began on 15 August 2018, The series was confirmed at the end of the eighth series final
episode in May 2018. The cast members for this series were confirmed on 23 July 2018, and features former Made in Chelsea cast member Daisy Robins, as well as
The Valleys star Natalee Harris. The series was filmed in Tulum, Mexico at the luxury villa Playaakun. This series it was revealed that the exes would have more
power than ever before, as the ``Tablet of Terror ''continued to throw twists at them.
</item 22>

<item 23>
One Last Time (Ariana Grande song)
"One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything". It was written by David Guetta, Savan Kotecha,
Giorgio Tuinfort, Rami Yacoub, and Carl Falk. The song was produced by the latter two, with Tuinfort serving as a co-producer and Ilya serving both as a
co-producer and vocal producer. "One Last Time" was first released on the iTunes Store on August 22, 2014 as the second promotional single from the album. On
February 10, 2015, the song was sent to contemporary hit radio as the fifth and final single from the album. A French version of the song featuring French
singer Kendji Girac, alternatively titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland. It is also included on the deluxe
version of Girac's debut studio album "Kendji" (2015). An Italian version of the song featuring Italian rapper Fedez was released on May 26, 2015 only in Italy.
</item 23>

<item 24>
Hellos and Goodbyes
Hellos & Goodbyes by Buck-O-Nine was released in 2000 on Offramp Records, and consists of fifteen tracks recorded at a live performance in Japan in 1999, plus
five previously unreleased studio tracks. This album features drummer Jeff Hawthorne, who became the band's permanent drummer in 1998, and bassist John Bell,
who joined the band just a few weeks prior to their tour of Japan. In fact, Bell's first live performances with the band were on this tour. The studio tracks
were recorded later in 1999, at the same studio where "Libido" was recorded. Offramp Records was a label started by singer Jon Pebsworth and his wife Laura. The
label also released an album by The Scrimmage Heroes, band Buck-O-Nine toured with on its last U.S. tour. The tour ended prematurely when John Bell became ill
and required emergency surgery.
</item 24>

<item 25>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 25>

<item 26>
The King of Rome
McNeill has subsequently performed the song, and a live recording is available on his 2000 album with Iain MacKintosh, Live and Kicking.American folksinger
Vance Gilbert recorded it for his 1994 album Edgewise and Canadian folk musician Garnet Rogers recorded it for his album Small Victories (1990) and again on his
live album Summer Lightning (2004). The band Half Man Half Biscuit also recorded a version of the song for a BBC radio session, though it remains unreleased. At
the BBC Radio 2 Folk Awards in 2012, The Unthanks performed the song,  with accompaniment from the Brighouse and Rastrick Brass Band. It appears on the 2012
album The Unthanks with Brighouse and Rastrick Brass Band.
</item 26>

<item 27>
Is She Really Going Out with Him?
``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater
commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
</item 27>

<item 28>
Something to Sing About (2000 film)
Something to Sing About is a 2000 American Christian drama film directed by Charlie Jordan, and starring Irma P. Hall, Darius McCrary, Kirk Franklin, Tamera
Mowry, Rashaan Nall, and Helen Martin. It was produced by John Shepherd of World Wide Pictures. The storyline revolves around a young man, Tommy, an ex-convict
who is trying to make a more fulfilling life for himself. It was the last film appearance for theater, film and television actress Helen Martin.
</item 28>

<item 29>
Live and Beyond
Live And Beyond is the first, live album by Eric Johnson's side-project Alien Love Child. The album was recorded in 2000, Texas and features Chris Maresh on
bass guitar and Bill Maddox on drums with guest vocals by Malford Milligan. It also features one studio recorded track, "World of Trouble". The song "Rain"
written by Chris Maresh was nominated for a Grammy Award for Best Pop Instrumental Performance in 2002.
</item 29>

<item 30>
America's Got Talent
During the live shows, a group of acts ranging from only a Top 20 (season two), to as many as 60, compete for viewers' and judges' votes. In the first season,
the judges could not end an act's performance, but could either ``check ''or`` X'' the performance during their critique. Since season two (2007), judges have
been able to end an act's performance early, and the ``check ''was removed. Generally, acts each perform first in a live round consisting of a series of
quarterfinals. In seasons with YouTube auditions, the round of live judging of YouTube finalists takes place then, as part of these quarterfinals. Then there
may be additional shows for`` Wild Card'' acts -- acts that one or more of the judges select to be given one more chance for audience vote despite previous
elimination. From these shows, the existing group is narrowed through votes by the public and / or the judges (depending on the season).
</item 30>

<item 31>
High School Musical: Get in the Picture
High School Musical: Get in the Picture is a reality-based TV series, which debuted July 20, 2008 on the television channel ABC. Stan Carrizosa was named the
winner on September 8, 2008. Tierney Chamberlain was the runner-up.
</item 31>

<item 32>
Beyoncé
Beyoncé Giselle Knowles-Carter (/biːˈjɒnseɪ/ bee-YON-say) (born September 4, 1981) is an American singer, songwriter, record producer and actress. Born and
raised in Houston, Texas, she performed in various singing and dancing competitions as a child, and rose to fame in the late 1990s as lead singer of R&B
girl-group Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best-selling girl groups of all time. Their hiatus saw
the release of Beyoncé's debut album, Dangerously in Love (2003), which established her as a solo artist worldwide, earned five Grammy Awards and featured the
Billboard Hot 100 number-one singles "Crazy in Love" and "Baby Boy".
</item 32>

<item 33>
...Baby One More Time (song)
In 2011,``... Baby One More Time'' was voted the best music video of the 1990s. It has been featured on all of her greatest hits and other compilation albums.
</item 33>

<item 34>
Queen (band)
Their performance at 1985's Live Aid is ranked among the greatest in rock history by various music publications, with a 2005 industry poll ranking it the best.
In 1991, Mercury died of bronchopneumonia, a complication of AIDS, and Deacon retired in 1997. Since then, May and Taylor have occasionally performed together,
including with Paul Rodgers (2004–09) and with Adam Lambert (since 2011). In November 2014, Queen released a new album, Queen Forever, featuring vocals from the
late Mercury.
</item 34>

<item 35>
Write This Down (band)
Write This Down is an American Christian rock band from Minneapolis, Minnesota. Formed in 2005, the band consists of vocalists and guitarists Nate Rockwell and
Mike Kuwica, bassist Nick Lombardo and drummer Chad Nichols. Their music has been featured on Internet-based radio stations, receiving regular rotation on
RadioU and ChristianRock.Net. On May 10, 2010, their album, "Write This Down", peaked at No. 45 on "Billboard's" Christian Albums chart.
</item 35>

<item 36>
Chasing Cars
The song was featured in the 2016 documentary Holy Hell about the 1980s West Hollywood cult Buddhafield and its allegedly manipulative and abusive leader. The
song plays on toward the end of the documentary as ex-members of the cult are seen dancing in a field and while crying. The song is referenced by Ed Sheeran in
his song ``All of the Stars ''. Grey's Anatomy Season 7, Episode 18,`` Song Beneath the Song'', featured characters singing ``Chasing Cars ''in a musical
episode.
</item 36>

<item 37>
Tom Browne (trumpeter)
Tom Browne (born October 30, 1954 in Queens, New York, United States) is an American jazz trumpeter, who rose to prominence first through his early work with
Sonny Fortune, and scored two major hits in 1980 and 1981: the No. 1 US "Billboard" R&B single "Funkin' for Jamaica (N.Y.)" and the No. 4 US R&B single, "Thighs
High (Grip Your Hips and Move)". Later in 1982 he released a minor hit called, "Fungi Mama (bebopafunkadiscolypso)" which was also recorded on the Arista record
label. It reached number 58 in the UK chart.
</item 37>

<item 38>
Hepsi 1
Hepsi 1 is a popular television show in Turkey, broadcasting on the national network ATV. The show began in 2007. It stars the members of the Turkish pop
singing group Hepsi.
</item 38>

<item 39>
Reese and the Smooth Ones
Reese and the Smooth Ones is a 1969 album by the Art Ensemble of Chicago recorded in Paris for the French BYG Actuel label. It features performances by Lester
Bowie, Joseph Jarman, Roscoe Mitchell and Malachi Favors Maghostut.
</item 39>

<item 40>
One Last Time (Ariana Grande song)
The music video was visually presented as a found footage, similar to Landis' previous work Chronicle. The ``One Last Time ''music video was released on
February 15, 2015 on Vevo. It surpassed 100 million views on June 8, making it Grande's sixth Vevo - certified music video after`` Love Me Harder''.
</item 40>

<item 41>
My Moment (Rebecca Black song)
"My Moment" is a song by American recording artist Rebecca Black. It is a self-empowerment follow-up song to her first single "Friday", addressed to the
"haters" who criticized her previous release. The song was written and produced by Brandon "Blue" Hamilton and Quinton Tolbert, and co-produced by Charlton
Pettus. It was released on the iTunes Store under the label RB Records as Black's second single on July 19, 2011. RB Records was established by Black herself,
after disputes over ownership and distribution of her previous single, "Friday".
</item 41>

<item 42>
Ex on the Beach (British TV series)
The seventh series of the show began on 20 June 2017. This series was filmed on location on the island of Bali in Indonesia. The series was confirmed on 26
February 2017. The cast members for the series were confirmed on 23 May 2017 which include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island
contestants Max Morley and Josh Ritchie, as well as Beauty School Cop Outs cast member Savannah Kemplay. Marty and Josh had previously appeared in the third and
sixth series of the show respectively.
</item 42>

<item 43>
Addicted (Ace Young song)
"Addicted" is Ace Young's second single, after his 2006 song "Scattered". "Addicted" is the first and only single from his self-titled 2008 CD. The song was
written by Desmond Child and Andreas Carlsson, who was part of the team who wrote for the Backstreet Boys. It was produced by Desmond Child.
</item 43>

<item 44>
Bone Thugs-n-Harmony
Due to conflicts within the group, longtime members Krayzie Bone and Wish Bone officially left the group in April 2011 to work with their independent label, The
Life Entertainment. They would later return, officially re-unifying the group. In August 2013, however, Layzie Bone announced that he would be stepping aside to
work more on his solo career. In the same month, BTNH signed with eOne Entertainment (formerly known as Koch Records), who they had previously partnered with to
release 2006's Thug Stories. Layzie Bone has since re-united with the group. On April 28th the entire group performed a show in Biloxi, MS along with Juvenile &
Nelly. On June 1st of 2018, Bone Thugs will be reuniting for a show just outside Boston, Massachusetts, at the Wonderland Ballroom in Revere, MA.
</item 44>

<item 45>
Be the One (album)
Be the One is the second studio album by Jackie Jackson, released on September 9, 1989. The musicians included Paul Jackson, Jr., Jeff Lorber, Robert Brookins
and Gerald Albright.
</item 45>

<item 46>
Wild Thing (Tone Lōc song)
``Wild Thing ''Single by Tone Lōc from the album Lōc - ed After Dark Released January 1989 Recorded Genre Rap rock Length 4: 23 Label Delicious Vinyl Songwriter
(s) Anthony Terrell Smith, Matt Dike, Marvin Young Producer (s) Matt Dike, Michael Ross Tone Lōc singles chronology`` Wild Thing'' (1989) ``Funky Cold Medina
''(1989)`` Wild Thing'' (1989) ``Funky Cold Medina ''(1989)
</item 46>

<item 47>
The Beatles
The Beatles were an English rock band formed in Liverpool in 1960. With members John Lennon, Paul McCartney, George Harrison and Ringo Starr, they became widely
regarded as the foremost and most influential act of the rock era. Rooted in skiffle, beat and 1950s rock and roll, the Beatles later experimented with several
musical styles, ranging from pop ballads and Indian music to psychedelia and hard rock, often incorporating classical elements and unconventional recording
techniques in innovative ways. In 1963 their enormous popularity first emerged as ``Beatlemania ''; as the group's music grew in sophistication, led by primary
songwriters Lennon and McCartney, the band were integral to pop music's development into an art form and came to be perceived as an embodiment of the ideals
shared by the counterculture of the 1960s.
</item 47>

<item 48>
You're Still the One
It depicts Twain on a beach at night and features model John Devoe, who later appeared in her video for ``That Do n't Impress Me Much ''. The video received
heavy rotation, it was Twain's first video to be played on non-country - specific stations such as MTV, VH1, and MuchMusic. The video won awards at the
Billboard Music Video Awards, VH1 Viewer's Choice Awards, and was nominated for an MTV Video Music Award. Two versions of the video were made, one with the
'Original Album Version', released to country channels, and the 'International Version' released to pop and international stations. The 'International Version'
of the video is available on Twain's DVD The Platinum Collection.
</item 48>

<item 49>
Unbreakable (James Cottriall song)
"Unbreakable" is the debut single by English musician James Cottriall, from his first studio album "Sincerely Me". It was released in Austria as a digital
download on 9 April 2010, it received massive support from almost every local and national Austrian radio station. The song was written by James Cottriall and
produced by Alexander Kahr. It entered the Austrian Singles Chart at number 47 and peaked to number 16, It reached number 1 in the Ö3 Hörercharts (Most
Requested Charts for Austria) and remained in the Top 40 Charts for 20 weeks. The song was also featured on the Ö3 Greatest Hits vol. 50 and AustroPop Forever
Vol. 4 compilation albums.
</item 49>

<item 50>
Beyoncé
The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for
"Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The
Closer I Get to You" with Luther Vandross.
</item 50>

<item 51>
Because (Beatles song)
"Because" is a song written by John Lennon (credited to Lennon–McCartney) and recorded by the English rock band the Beatles. It was released on their 1969 album
"Abbey Road", immediately preceding the extended medley on side two of the record. It features a prominent three-part vocal harmony by Lennon, Paul McCartney,
and George Harrison, recorded three times to make nine voices in all.
</item 51>

<item 52>
Neil Reid
Neil Reid (born 1959) is a Scottish former child singing star, winner of ITV's Opportunity Knocks, and the holder of the title youngest person to reach number
one on the UK Albums Chart.
</item 52>

<item 53>
2 of One
2 of One is a video album by the American thrash metal band Metallica. It was released on June 6, 1989, through Elektra Entertainment and features two versions
of the group's first music video "One", from its fourth studio album "...And Justice for All". The music video was directed by Bill Pope and Michael Salomon and
was filmed in Los Angeles, California.
</item 53>

<item 54>
No Ordinary Girl
No Ordinary Girl is the debut album by Jordan Pruitt, released in the United States on February 6, 2007 by Hollywood Records. The album debuted and peaked at
number sixty-four on the "Billboard" 200 with 14,000 copies sold in its first week and to date has sold 187,887 in the United States. This album had moderate
success because of the songs included in the Disney Channel movies "Read It and Weep" and "Jump In". Pruitt supported the album with "The Cheetah Girls The
Party's Just Begun Tour" and "".
</item 54>

<item 55>
I Belong to Me
"I Belong to Me" is a song by American recording artist Jessica Simpson from her fifth studio album, "A Public Affair". The song was written by Diane Warren and
produced by Stargate. It was released on September 26, 2006 by Epic Records, as the second single from the album. Originally the song was not included in the
standard version of the album, but was released in a version of Walmart as a bonus track. The lyrics of "I Belong to Me" is constructed in verse-chorus format
and focuses on the dissatisfaction of love.
</item 55>

<item 56>
Ex on the Beach (American TV series)
Ex on the Beach Genre Reality game show Presented by Romeo Miller Country of origin United States Original language (s) English No. of seasons No. of episodes
10 Production Location (s) Hilo, Hawaii Release Original network MTV Original release April 19, 2018 (2018 - 04 - 19) -- present Chronology Related shows Are
You the One? The Bachelor The Bachelorette Bad Girls Club Big Brother The Challenge Vanderpump Rules External links Website
</item 56>

<item 57>
Ex on the Beach (British series 7)
The seventh series of Ex on the Beach, a British television programme is expected to begin on 20 June 2017 on MTV. The series was confirmed on 26 February 2017.
The group of cast for this series include Geordie Shore stars Chloe Ferry and Marty McKenna, Love Island contestants Max Morley and Josh Ritchie, as well as
Beauty School Cop Outs cast member Savannah Kemplay. Star of series five David Hawley also featured in this series. Marty and Josh had also previously appeared
in the third and sixth series of the show respectively.
</item 57>

<item 58>
America's Got Talent
Acts then move on to a semifinal round, and even further rounds (such as a ``Top 8 ''or a`` Top 10'', depending on the season) through a series of weekly shows,
which trim the number of acts down each time based on a public vote. In the majority of seasons, judges have had no vote from the semifinals. All these rounds
culminate in a live final, which has consisted of anywhere from four to ten acts throughout the seasons. The act with the most votes is declared the winner,
given $1 million, and, since season three (2008), a chance to headline a show on the Las Vegas Strip.
</item 58>

<item 59>
Cool It Now
With the group now signed to MCA Records, "Cool It Now" (and the album from which it came) was given more extensive and widespread promotion than any single
from their previous album (which had been released through a smaller, independent label), and helped bring the group a bigger fan base. The song was the group's
first top 10 pop single, peaking at number four on the pop chart, and their second number one R&B hit.
</item 59>

<item 60>
The X Factor (British series 7)
For their qualifying song, and their first as a group, at judges' houses, One Direction sang an acoustic version of ``Torn ''. In week 1 of the live shows, they
performed`` Viva la Vida'' and were safe for the week. Week 2 was ``Musical Heroes ''and One Direction sang`` My Life Would Suck Without You'', which received
positive comments from the judges; Minogue called them ``five heartthrobs ''and praised their performance, Cole called them`` cute'', and Cowell said ``You are
the most exciting pop band in the country right now. ''They sang`` Nobody Knows'' in week 3 and ``Total Eclipse of the Heart ''in week 4. In week 4, girl band
Belle Amie were eliminated, leaving One Direction as Cowell's last remaining act. They sang`` Kids in America'' in week 5, ``Something About the Way You Look
Tonight ''in week 6, and`` All You Need Is Love'' in week 7. They were safe each week, never once being in the bottom two.
</item 60>

<item 61>
Don't Stop Believin'
A reprise of the Pilot version is featured in the 2015 episode`` 2009''.
</item 61>

<item 62>
Sunshine in the Rain
"Sunshine in the Rain" is an electronica song performed by Swedish band BWO. The song was released as a sixth single from their first album, Prototype in
Sweden, on 15 September 2005.
</item 62>

<item 63>
...Baby One More Time (song)
``... Baby One More Time ''was released on October 23, 1998 through Jive Records. It reached number one in every country it charted in, including the United
Kingdom, where it earned double - platinum certification from the British Phonographic Industry (BPI) and became the country's best - selling song of 1999. The
song is one of the best - selling singles of all time, with over 7 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as
a student from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The
music video was later referenced in the music video of`` If U Seek Amy'' (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit
while wearing pink ribbons in her hair. In 2010, the music video for ``... Baby One More Time ''was voted the third most influential video in the history of pop
music, in a poll held by Jam!.
</item 63>

<item 64>
American Idol
The American Idol Songwriter contest was also held this season. From ten of the most popular submissions, each of the final two contestants chose a song to
perform, although neither of their selections was used as the "coronation song". The winning song, "The Time of My Life", was recorded by David Cook and
released on May 22, 2008.
</item 64>

<item 65>
Shut Up and Dance (Walk the Moon song)
The music video, a 1980s club - themed movie - style music video, was released on YouTube on October 23, 2014. It stars professional dancer Lauren Taft
alongside Petricca.
</item 65>

<item 66>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 66>

<item 67>
The Best of British £1 Notes
The Best of British £1 Notes is a compilation album and DVD by John Lydon showing his work not only with the Sex Pistols and Public Image Ltd (PiL) but also as
a solo artist and collaborator and features "The Rabbit Song", a new song from his as yet unreleased second solo album. It was released by EMI and Virgin
Records.
</item 67>

<item 68>
Beyoncé
Beyoncé's first solo recording was a feature on Jay - Z's ``'03 Bonnie & Clyde ''that was released in October 2002, peaking at number four on the U.S. Billboard
Hot 100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo
efforts. The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead
single,`` Crazy in Love'', featuring Jay - Z, became Beyoncé's first number - one single as a solo artist in the US. The single ``Baby Boy ''also reached number
one, and singles,`` Me, Myself and I'' and ``Naughty Girl '', both reached the top - five.
</item 68>

<item 69>
The End (Beatles song)
All four Beatles have a solo in ``The End '', including a Ringo Starr drum solo. Starr disliked solos; he preferred to cater drumwork to whoever sang in a
particular performance. The take in which he performed the solo originally had guitar and tambourine accompaniment, but other instruments were muted during
mixing giving the effect of a drum solo. The additional instruments were restored for a remix on the Anthology 3 compilation album. The drum solo was also later
used at the beginning of`` Get Back'' on the 2006 album Love.
</item 69>

<item 70>
The Biggest Loser (season 1)
The Biggest Loser (season 1) is the first season of the NBC reality television series entitled "The Biggest Loser", which premiered on October 19, 2004. The
show features overweight contestants competing to lose the largest percentage of their body weight and receive the title of 'Biggest Loser,' along with a
$250,000 grand prize. The first season featured twelve contestants divided into two teams of six players. The teams were each led by a personal trainer, Bob
Harper with the Blue Team and Jillian Michaels with the Red Team. The first season was hosted by Caroline Rhea.
</item 70>

<item 71>
American Idol
David Archuleta's performance of John Lennon's "Imagine" was considered by many as one of the best of the season. Jennifer Lopez, who was brought in as a judge
in season ten, called it a beautiful song-moment that she will never forget. Jason Castro's semi-final performance of "Hallelujah" also received considerable
attention, and it propelled Jeff Buckley's version of the song to the top of the Billboard digital song chart. This was the first season in which contestants'
recordings were released onto iTunes after their performances, and although sales information was not released so as not to prejudice the contest, leaked
information indicated that contestants' songs frequently reached the top of iTunes sales charts.
</item 71>

<item 72>
He Wasn't Man Enough
"He Wasn't Man Enough" is a song by American R&B recording artist and songwriter Toni Braxton and released by LaFace Records on March 7, 2000 as the lead single
from her third studio album, "The Heat" (2000). The song was produced by Rodney "Darkchild" Jerkins. "He Wasn't Man Enough" is an uptempo dance-pop and R&B
inspired song that differs in genre from Braxton's previous ballads.
</item 72>

<item 73>
Shelby Corcoran
Shelby Corcoran is a recurring fictional character from the Fox musical comedy - drama series Glee. Portrayed by actress Idina Menzel, Shelby was introduced in
the fourteenth episode of the show as the coach of Vocal Adrenaline, a rival show choir to New Directions, the show's primary musical group. Fans had lobbied
for Menzel to be cast as Rachel Berry's (Lea Michele) biological mother, due to the strong physical resemblance between Menzel and Michele. After it is revealed
that Shelby is, in fact, Rachel's biological mother, Shelby discloses that she had signed a contract that stated that she could not seek out her daughter until
she was eighteen. She tells Rachel that instead of trying to act like mother and daughter, they should just be grateful that they have met, and maintain their
distance.
</item 73>

<item 74>
Turn Around (5, 4, 3, 2, 1)
"Turn Around (5, 4, 3, 2, 1)" is a song by American rapper Flo Rida from his third studio album, "Only One Flo (Part 1)". It was released as the second single
on 8 November 2010 in the United States. The song contains samples of "Din Daa Daa" by German dance singer George Kranz, and "Oh Yeah" by Swiss electronica band
Yello. It debuted at number 98 on the "Billboard" Hot 100 and was featured prominently in the closing credits of "The Hangover Part II". It was the second such
use of a Flo Rida song in the closing credits of a film from "The Hangover" franchise—the first was "Right Round", which also featured DJ Frank E and was used
in the closing credits of "The Hangover".
</item 74>

<item 75>
Pitch Perfect 3
The Bellas are left in disgrace after the incident with no hopes of winning the competition until Stacie calls the girls to inform she has given birth to a baby
girl and named her Bella. This motivates the Bellas to just perform their hearts out without trying to win. Back at the USO competition, the Bellas perform
tremendously to adoring crowds through different performances, repairing their reputation and chances to win in the process. Fergus is accepted by Amy, who
believes he came to one of their performances to see her. He accidentally reveals that he has not seen her perform at all, while confessing that he is only
trying to acquire an offshore account Amy's mother set up which contains US $180 million. After Amy shuts out Fergus again, Chicago and Zeke escort her away
from her father, who swears revenge on her. Meanwhile, only Beca is asked personally by DJ Khaled to open for him, disregarding the other Bellas. Beca politely
declines the offer and leaves to her room. Later, the Bellas are taken away by a Frenchman in a dark grey van out onto a yacht in a nearby harbor.
</item 75>

<item 76>
Select Records
Select Records is an American record label. Among its most popular acts were the Real Roxanne, Chubb Rock, AMG, The Jerky Boys, Kid 'n Play, UTFO, Whistle, and
Gary Private. From 1990 to 1995, it had a distribution deal with Elektra Records and is still distributed by the Warner Music Group's Alternative Distribution
Alliance. It also had a dance-music sub-label called Active Records.
</item 76>

<item 77>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 77>

<item 78>
Sons of the Never Wrong
The Sons of the Never Wrong is a Chicago-based singer/songwriter folk music trio founded in 1992. Current band members are Bruce Roper, Deborah Lader (since
1998), and Sue Demel.
</item 78>

<item 79>
One Last Time (Ariana Grande song)
The music video was filmed in early January 2015 and it also stars Matt Bennett, who was also Grande's co-star from the Nickelodeon sitcom Victorious. Max
Landis also confirmed that one of the voices of the news reporters in the beginning of the video was actress Elizabeth Gillies, who also co-starred in
Victorious with Grande and Bennett. Gillies previously appeared Grande's music video for her single ``Right There ''(2013). Around that time, Max Landis
revealed`` One Last Time'' as Grande's next single after tweeting, ``Earth will pass catastrophically through the tail of the comet Eurydice in one week. Gather
family and lovers close, one... last... time ''. The lyric video for`` One Last Time'' was released on Grande's official Vevo on February 6, 2015, at the same
time it was announced that the music video was finished. On February 12, 2015, three days before the release of the music video, Grande released a teaser of the
music video via Instagram.
</item 79>

<item 80>
Let It Be
The master take was recorded on 31 January 1969, as part of the ``Apple studio performance ''for the project. McCartney played Blüthner piano, Lennon played six
- string electric bass (replaced by McCartney's own bass part on the final version at the behest of George Martin), George Harrison and Ringo Starr assumed
their conventional roles, on guitar and drums respectively, and Billy Preston contributed on organ. This was one of two performances of`` Let It Be'' that day.
The first version, designated take 27 - A, would serve as the basis for all officially released versions of the song. The other version, take 27 - B, was
performed as part of the ``live studio performance '', along with`` Two of Us'' and ``The Long and Winding Road ''. This performance, in which Lennon and
Harrison harmonised with McCartney's lead vocal and Harrison contributed a subdued guitar solo, can be seen in the film Let It Be.
</item 80>

<item 81>
Dancing with the Stars (American season 24)
2017 1.8 6 11.18 2 (tied) N / A 1.95 N / A 13.15 6`` Week 6: Boy Bands vs. Girl Groups Night'' April 24, 2017 1.6 6 10.35 7 N / A N / A N / A N / A 7 ``Week 7:
A Night at the Movies Night ''May 1, 2017 1.6 6 10.31 8 (tied) N / A N / A N / A N / A 8`` Week 8: Quarterfinals'' May 8, 2017 1.5 6 9.95 10 (tied) N / A N / A
N / A N / A 9 ``Week 9: Semifinals ''May 15, 2017 1.5 5 10.07 7 (tied) N / A N / A N / A N / A 10`` Week 10: The Finals'' May 22, 2017 1.
</item 81>

<item 82>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 82>

<item 83>
Beyoncé
Beyoncé's first solo recording was a feature on Jay Z's "'03 Bonnie & Clyde" that was released in October 2002, peaking at number four on the U.S. Billboard Hot
100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo efforts.
The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead single, "Crazy
in Love", featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US. The single "Baby Boy" also reached number one, and singles, "Me,
Myself and I" and "Naughty Girl", both reached the top-five.
</item 83>

<item 84>
Beyoncé
A self-described "modern-day feminist", Beyoncé creates songs that are often characterized by themes of love, relationships, and monogamy, as well as female
sexuality and empowerment. On stage, her dynamic, highly choreographed performances have led to critics hailing her as one of the best entertainers in
contemporary popular music. Throughout a career spanning 19 years, she has sold over 118 million records as a solo artist, and a further 60 million with
Destiny's Child, making her one of the best-selling music artists of all time. She has won 20 Grammy Awards and is the most nominated woman in the award's
history. The Recording Industry Association of America recognized her as the Top Certified Artist in America during the 2000s decade. In 2009, Billboard named
her the Top Radio Songs Artist of the Decade, the Top Female Artist of the 2000s and their Artist of the Millennium in 2011. Time listed her among the 100 most
influential people in the world in 2013 and 2014. Forbes magazine also listed her as the most powerful female musician of 2015.
</item 84>

<item 85>
Just Be Free
Just Be Free is a demo album released by Warlock Records featuring music recorded by American singer Christina Aguilera. After finishing her run on "The New
Mickey Mouse Club", a then fifteen-year-old Aguilera began recording the album with New Jersey-based producers Roberts Alleca and Michael Brown. The pair gave
Aguilera the opportunity to use a recording studio and presented her with demo music with the understanding that they could use the material for their own
purpose, but also claiming they would not commercially release the recordings. Musically, the album consisted of dance style tracks as well as ballads, and saw
Aguilera performing in Spanish language songs. The record was conceived to showcase Aguilera's vocals in an effort to reach out to record labels, a venture
which actually backfired after the recordings were not very well received among critics. Six years after the completion of the album and Aguilera had achieved
mainstream success, Brown and Allecca released the record and "Just Be Free" has sold over 128,000 copies in the United States.
</item 85>

<item 86>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 86>

<item 87>
The X Factor (British series 7)
They were safe each week, never once being in the bottom two. For weeks 8 and 9, they performed ``Summer of 69 ''and`` You Are So Beautiful'' in week 8 and
``Only Girl (in the World) ''and`` Chasing Cars'' in week 9. They were safe both times, making it to the final live show, being the first ever manufactured
group to do so. In week 10, they performed ``Your Song ''. After performing`` Torn'' in the final, One Direction finished in third place behind runner - up
Rebecca Ferguson and winner Matt Cardle.
</item 87>

<item 88>
Live in the UK 2008
Live in the UK 2008 is a live album by American rock band Paramore. The album is limited edition, with only a small number released featuring 3 live
performances in Manchester, Brixton and Birmingham. It is believed that only 1000 copies of this release were made. Originally, there was going to be an option
at each of the concerts to choose which live album could be bought. This was changed to only the Manchester live album being available at each of the dates.
Brixton and Birmingham live albums had to be bought by February 5.
</item 88>

<item 89>
Wilson Phillips
Wilson Phillips is an American vocal group consisting of Carnie Wilson, Wendy Wilson, and Chynna Phillips, the daughters, respectively, of Brian Wilson of The
Beach Boys and of John and Michelle Phillips of The Mamas & the Papas.
</item 89>

<item 90>
Take It to the Limit (Eagles song)
The song was written by Eagles' members Randy Meisner, Don Henley and Glenn Frey. Meisner, who sang lead on it, says the song began as his solo composition. As
it remained unfinished when time came for the One of These Nights album to be recorded, Henley and Frey assisted Meisner in completing it. Meisner's performance
of the song was popular with the audience in Eagles' concerts, but disputes over his reluctance to perform it would also directly lead to Meisner's departure
from the band.
</item 90>

<item 91>
Ex on the Beach (British series 8)
The eighth series of Ex on the Beach, a British television programme is expected to begin on 20 March 2018. The series was confirmed in August 2017. The cast
members for this series were confirmed on 20 February 2018, and includes Geordie Shore star Marnie Simpson as well as The X Factor contestant, and Stereo Kicks
and Union J singer Casey Johnson.
</item 91>

<item 92>
Autograph (Russian band)
After a triumphal success and exhaustive touring throughout the USSR, Autograph became the first Soviet rock-group to achieve commercial success in the West,
having toured more than 30 countries. On July 13, 1985, the band - the only one to represent the entire Eastern Europe - took part in Bob Geldof's Live Aid
concert, performing before more than 2.5 billion people worldwide (transmitted live from Moscow). The signature song they performed was "Нам нужен мир" (or "Nam
Nuzhen Mir - We Need Peace").
</item 92>

<item 93>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 93>

<item 94>
Ring the Alarm
"Ring the Alarm" is a song recorded by American singer Beyoncé for her second studio album, "B'Day" (2006). It was written by Knowles, Kasseem "Swizz Beatz"
Dean and Sean Garrett. Columbia Records released "Ring the Alarm" as the second single from "B'Day" in the United States on October 17, 2006, while
"Irreplaceable" (2006) was serviced as the album's second international and third US single. The song's development was motivated by Knowles' role in the
Broadway musical adaptation "Dreamgirls" (2006). The cover art of "Ring the Alarm" proved controversial because Knowles used alligators during the photography
session. PETA declared that Knowles' posing with a baby alligator was arguably abusive to an animal.
</item 94>

<item 95>
Beyoncé
Beyoncé Giselle Knowles was born in Houston, Texas, to Celestine Ann "Tina" Knowles (née Beyincé), a hairdresser and salon owner, and Mathew Knowles, a Xerox
sales manager. Beyoncé's name is a tribute to her mother's maiden name. Beyoncé's younger sister Solange is also a singer and a former member of Destiny's
Child. Mathew is African-American, while Tina is of Louisiana Creole descent (with African, Native American, French, Cajun, and distant Irish and Spanish
ancestry). Through her mother, Beyoncé is a descendant of Acadian leader Joseph Broussard. She was raised in a Methodist household.
</item 95>

<item 96>
Beyoncé
At the 57th Annual Grammy Awards in February 2015, Beyoncé was nominated for six awards, ultimately winning three: Best R&B Performance and Best R&B Song for
"Drunk in Love", and Best Surround Sound Album for Beyoncé. She was nominated for Album of the Year but the award was won by Beck for his Morning Phase album.
In August, the cover of the September issue of Vogue magazine was unveiled online, Beyoncé as the cover star, becoming the first African-American artist and
third African-American woman in general to cover the September issue. She headlined the 2015 Made in America festival in early September and also the Global
Citizen Festival later that month. Beyoncé made an uncredited featured appearance on the track "Hymn for the Weekend" by British rock band Coldplay, on their
seventh studio album A Head Full of Dreams (2015), which saw release in December. On January 7, 2016, Pepsi announced Beyoncé would perform alongside Coldplay
at Super Bowl 50 in February. Knowles has previously performed at four Super Bowl shows throughout her career, serving as the main headliner of the 47th Super
Bowl halftime show in 2013.
</item 96>

<item 97>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 97>

<item 98>
I Want It All (Queen song)
``I Want It All ''is a song by British rock band Queen, featured on their 1989 studio album The Miracle. Written by guitarist and backing vocalist Brian May
(but credited to Queen) and produced by David Richards, it was released as the first single from the album on 2 May 1989.`` I Want It All'' reached # 3 on both
the UK Singles Chart and the American Billboard Hot Mainstream Rock Tracks chart, # 50 on the Billboard Hot 100 chart and # 1 in other European territories,
including Spain, where Los 40 Principales regularly played the song during the month of July 1989.
</item 98>

<item 99>
I'll Be Over You
``I'll Be Over You ''is a hit single by the American rock band Toto. Released as the lead single from their 1986 album, Fahrenheit, the song reached number
eleven on the Billboard Hot 100 chart in 1986. Lead vocals were sung by guitarist Steve Lukather, who co-wrote the song with hit songwriter Randy Goodrum (one
of several collaborations between the two). Guest musician Michael McDonald provided the vocal counterpoint on the recording.
</item 99>

<item 100>
American Idol
Nick Fradiani won the season, defeating Clark Beckham. By winning, Fradiani became the first winner from the Northeast region. Fradiani released "Beautiful
Life" as his coronation single while Beckham released "Champion". Jax, the third place finalist, also released a single called "Forcefield".
</item 100>
=== END ITEM id=5f651d1c557b3041 ===
