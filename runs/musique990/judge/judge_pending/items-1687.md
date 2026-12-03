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

=== ITEM id=569f9d4542a546ca ===
Gold sentences and facts:
Sentence 0: Beyoncé's first solo recording was a feature on Jay Z's "'03 Bonnie & Clyde" that was released in October 2002, peaking at number four on the U.S. Billboard Hot 100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo efforts. The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead single, "Crazy in Love", featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US. The single "Baby Boy" also reached number one, and singles, "Me, Myself and I" and "Naughty Girl", both reached the top-five. The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for "Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The Closer I Get to You" with Luther Vandross.
  Fact 0.0: Beyoncé's first solo recording was a feature on Jay Z's '03 Bonnie & Clyde.
  Fact 0.1: That feature was released in October 2002.
  Fact 0.2: That feature peaked at number four on the U.S. Billboard Hot 100 chart.
  Fact 0.3: Beyoncé's first solo album, Dangerously in Love, was released on June 24, 2003.
  Fact 0.4: Dangerously in Love was released after Michelle Williams and Kelly Rowland had released their solo efforts.
  Fact 0.5: Dangerously in Love sold 317,000 copies in its first week.
  Fact 0.6: Dangerously in Love debuted atop the Billboard 200.
  Fact 0.7: Dangerously in Love has since sold 11 million copies worldwide.
  Fact 0.8: The album's lead single, 'Crazy in Love', featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US.
  Fact 0.9: The single 'Baby Boy' also reached number one.
  Fact 0.10: The singles 'Me, Myself and I' and 'Naughty Girl' both reached the top five.
  Fact 0.11: The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards.
  Fact 0.12: The five awards were Best Contemporary R&B Album.
  Fact 0.13: The five awards included Best Female R&B Vocal Performance for 'Dangerously in Love 2'.
  Fact 0.14: The five awards included Best R&B Song and Best Rap/Sung Collaboration for 'Crazy in Love'.
  Fact 0.15: The five awards included Best R&B Performance by a Duo or Group with Vocals for 'The Closer I Get to You' with Luther Vandross.
Sentence 1: In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his different experiences all together in different verses.
  Fact 1.0: In an interview with Bill Maher, Jay-Z stated that this song was inspired by three different relationships he had in the past.
  Fact 1.1: Jay-Z stated that he wrote about his different experiences all together in different verses.

Retrieved items:
<item 1>
Talk to Me (Anita Baker song)
"Talk to Me" is a 1990 song by American recording artist Anita Baker. The song was released as the lead single in support of her "platinum" selling album,
"Compositions". "Talk to Me" became a top five R&B hit, peaking at number three on "Billboard's" Hot Black Singles and number four on Adult Contemporary Songs.
</item 1>

<item 2>
Madonna (entertainer)
The lead single "Give Me All Your Luvin'", featuring guest vocals from Minaj and M.I.A., became Madonna's record-extending 38th top-ten hit on the Billboard Hot
100.
</item 2>

<item 3>
Hints Allegations and Things Left Unsaid
Hints Allegations and Things Left Unsaid is the debut studio album by the American rock band Collective Soul. It was originally released on an indie label in
Atlanta called Rising Storm Records in 1993. The track "Shine" gained the band attention thanks to college radio. They later signed on with Atlantic Records and
the album was released on CD in 1994 under the Atlantic label.
</item 3>

<item 4>
That Wasn't Me
"That Wasn't Me" is a song by American recording artist Brandi Carlile. The song serves as the lead single off Carlile's fourth studio album, "Bear Creek".
</item 4>

<item 5>
Hannah Banana
She added that she is a fan herself, and ``was very impressed by the way Family Guy developed the episode, ''and thought it was`` a huge compliment for them to
refer to Miley as the ``perfect popstar.'' ''After voicing Cyrus, Marie was called back to Family Guy to voice Meg's friend Beth for`` several upcoming
episodes.'' Marie described Beth as a girl that is ``rarely addressed in conversation but loves to chime in whenever she can. ''The song in the episode sung by
Cyrus was written by Chevapravatdumrong, and composed and performed by Family Guy composer Walter Murphy.
</item 5>

<item 6>
Beyoncé
Beyoncé Giselle Knowles was born in Houston, Texas, to Celestine Ann "Tina" Knowles (née Beyincé), a hairdresser and salon owner, and Mathew Knowles, a Xerox
sales manager. Beyoncé's name is a tribute to her mother's maiden name. Beyoncé's younger sister Solange is also a singer and a former member of Destiny's
Child. Mathew is African-American, while Tina is of Louisiana Creole descent (with African, Native American, French, Cajun, and distant Irish and Spanish
ancestry). Through her mother, Beyoncé is a descendant of Acadian leader Joseph Broussard. She was raised in a Methodist household.
</item 6>

<item 7>
Beyoncé
Beyoncé has received numerous awards. As a solo artist she has sold over 15 million albums in the US, and over 118 million records worldwide (a further 60
million additionally with Destiny's Child), making her one of the best-selling music artists of all time. The Recording Industry Association of America (RIAA)
listed Beyoncé as the top certified artist of the 2000s, with a total of 64 certifications. Her songs "Crazy in Love", "Single Ladies (Put a Ring on It)",
"Halo", and "Irreplaceable" are some of the best-selling singles of all time worldwide. In 2009, The Observer named her the Artist of the Decade and Billboard
named her the Top Female Artist and Top Radio Songs Artist of the Decade. In 2010, Billboard named her in their "Top 50 R&B/Hip-Hop Artists of the Past 25
Years" list at number 15. In 2012 VH1 ranked her third on their list of the "100 Greatest Women in Music". Beyoncé was the first female artist to be honored
with the International Artist Award at the American Music Awards.
</item 7>

<item 8>
Beyoncé
Beyoncé's music is generally R&B, but she also incorporates pop, soul and funk into her songs. 4 demonstrated Beyoncé's exploration of 90s-style R&B, as well as
further use of soul and hip hop than compared to previous releases. While she almost exclusively releases English songs, Beyoncé recorded several Spanish songs
for Irreemplazable (re-recordings of songs from B'Day for a Spanish-language audience), and the re-release of B'Day. To record these, Beyoncé was coached
phonetically by American record producer Rudy Perez.
</item 8>

<item 9>
Lazy Love
"Lazy Love" is a song by American recording artist Ne-Yo, premiere online on May 14, 2012. It officially impacted Urban radio on May 29, 2012 and was released
on June 12, 2012 by Motown Records for purchase as a digital download. It is the first single from his album "R.E.D." The music video for the song premiered on
June 11, 2012. The song peaked at #25 on the "Billboard" Hot R&B/Hip Hop Songs chart. The music video was directed by Diane Martel.
</item 9>

<item 10>
Darlings (Kevin Drew album)
Darlings is the second solo album by Broken Social Scene co-founder Kevin Drew. It was released on March 18, 2014.
</item 10>

<item 11>
Beyoncé
Beyoncé Giselle Knowles-Carter (/biːˈjɒnseɪ/ bee-YON-say) (born September 4, 1981) is an American singer, songwriter, record producer and actress. Born and
raised in Houston, Texas, she performed in various singing and dancing competitions as a child, and rose to fame in the late 1990s as lead singer of R&B
girl-group Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best-selling girl groups of all time. Their hiatus saw
the release of Beyoncé's debut album, Dangerously in Love (2003), which established her as a solo artist worldwide, earned five Grammy Awards and featured the
Billboard Hot 100 number-one singles "Crazy in Love" and "Baby Boy".
</item 11>

<item 12>
Crying in the Rain
"Crying in the Rain" is a song written by Howard Greenfield and Carole King and originally recorded by The Everly Brothers. The single peaked at #6 on the U.S.
pop charts in 1962.
</item 12>

<item 13>
Grown Men Don't Cry
"Grown Men Don't Cry" is a song written by Tom Douglas and Steve Seskin and recorded by American country music artist Tim McGraw. It was released in April 2001
as the first single from McGraw's 2001 album "Set This Circus Down". The song reached number one on the US "Billboard" Hot Country Singles & Tracks (now Hot
Country Songs) chart and peaked at number 25 on the "Billboard" Hot 100.
</item 13>

<item 14>
Beyoncé
Beyoncé's first solo recording was a feature on Jay - Z's ``'03 Bonnie & Clyde ''that was released in October 2002, peaking at number four on the U.S. Billboard
Hot 100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo
efforts. The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead
single,`` Crazy in Love'', featuring Jay - Z, became Beyoncé's first number - one single as a solo artist in the US. The single ``Baby Boy ''also reached number
one, and singles,`` Me, Myself and I'' and ``Naughty Girl '', both reached the top - five.
</item 14>

<item 15>
Let It Be
The master take was recorded on 31 January 1969, as part of the ``Apple studio performance ''for the project. McCartney played Blüthner piano, Lennon played six
- string electric bass (replaced by McCartney's own bass part on the final version at the behest of George Martin), George Harrison and Ringo Starr assumed
their conventional roles, on guitar and drums respectively, and Billy Preston contributed on organ. This was one of two performances of`` Let It Be'' that day.
The first version, designated take 27 - A, would serve as the basis for all officially released versions of the song. The other version, take 27 - B, was
performed as part of the ``live studio performance '', along with`` Two of Us'' and ``The Long and Winding Road ''. This performance, in which Lennon and
Harrison harmonised with McCartney's lead vocal and Harrison contributed a subdued guitar solo, can be seen in the film Let It Be.
</item 15>

<item 16>
Madonna (entertainer)
In 2012, Madonna performed at Super Bowl XLVI halftime show, visualized by Cirque Du Soleil and Jamie King and featured special guests LMFAO, Nicki Minaj,
M.I.A. and Cee Lo Green. It became the then most-watched Super Bowl halftime show in history with 114 million viewers, higher than the game itself. It was also
revealed that the singer had signed a three-album deal with Interscope Records, who would act as the distributor in partnership with her 360 deal with Live
Nation. Her twelfth studio album, MDNA, was released in March 2012 and saw collaboration with various producers, most notably with William Orbit again and
Martin Solveig. The album was well received by music critics, with Priya Elan from NME calling it "a ridiculously enjoyable romp", citing its "psychotic,
soul-bearing stuff" as "some of the most visceral stuff she's ever done." MDNA debuted at number one on the Billboard 200 and many other countries worldwide.
Madonna surpassed Elvis Presley's record for the most number-one album by a solo artist in the UK.
</item 16>

<item 17>
Foolin' Myself
Foolin' Myself is an album of trio performances by the American jazz pianist Jaki Byard recorded in 1988 and released on the Italian Soul Note label.
</item 17>

<item 18>
She's a Woman
``She's a Woman ''has been described as an example of the rock and roll and rhythm and blues genres. The song, penned mainly by Paul McCartney (Lennon helped
with the lyric and bridge) was his attempt at imitating the vocal style of Little Richard. This is why the song is in such a high register, even for McCartney's
tenor range. Some takes of the song (especially recordings of live concerts) feature an extended outro.
</item 18>

<item 19>
The One That Got Away (Katy Perry song)
Originally titled ``In Another Life '', the song was produced by Dr. Luke and Max Martin, both of whom co-wrote it with Perry. It is a midtempo pop song
positioned on the piece of E major and has a tempo of 134 beats per minute. Joanna Holcombe from Yahoo! Music noted that the song is about first loves. Leah
Greenblatt from Entertainment Weekly, said that the song is`` a midtempo ode to a summer - after - high - school love with whom she recalls sharing Mustang
makeout sessions to Radiohead '''. Michael Wood from Spin magazine said that the song is one of the album's quieter cuts and that it recall (s) ``Perry's singer
- songwriter days at L.A.'s Hotel Café ''. The song follows the chord progression of E -- G ♯ m -- C ♯ m -- A, and Perry's vocal range spans from B to E. Kitty
Empire noticed that Perry's vocal is wistful throughout the song and that the references to June and Johnny Cash were unexpected.
</item 19>

<item 20>
Madonna (entertainer)
Madonna's Italian-Catholic background and her relationship with her parents are reflected in the album Like a Prayer. It was an evocation of the impact religion
had on her career. Her video for the title track contains Catholic symbolism, such as the stigmata. During The Virgin Tour, she wore a rosary and prayed with it
in the music video for "La Isla Bonita". The "Open Your Heart" video sees her boss scolding her in the Italian language. On the Who's That Girl World Tour, she
dedicated the song "Papa Don't Preach" to Pope John Paul II.
</item 20>

<item 21>
Song Cry
In an interview with Bill Maher, Jay - Z stated that this song was actually inspired by three different relationships he had in the past, and he wrote about his
different experiences all together in different verses.
</item 21>

<item 22>
Cry Me a River (Justin Timberlake song)
The video begins with a blonde woman, played by model and actress Lauren Hastings (allegedly portraying Britney Spears), walking out of her house hand - in -
hand with an unidentified man. The couple leaves in the woman's car (a silver Porsche) as Timberlake rolls down the window of a black Mercedes, from which he
and his friend have been watching the woman. Timberlake breaks into the house by throwing a rock through a window and proceeds through the woman's house, with
anti-gravity jumps and slides, not causing any other visible damage, except for kicking a picture frame of the woman across the living room. Then he searches
some drawers and finds a video camera, while the driver of the car, Timbaland, signals for his female accomplice in the back of the car, played by model Kiana
Bessa, to go in. She enters the house and goes with Timberlake to a bedroom, where she starts to undress and kiss him while being filmed. They stay in the
bedroom for a moment; then the accomplice exits the house but Timberlake stays.
</item 22>

<item 23>
Love King
Love King is the third studio album by American recording artist and producer The-Dream, released June 29, 2010, on Radio Killa Records with distribution by Def
Jam Recordings. He produced the album with Christopher "Tricky" Stewart and Los Da Mystro. It expands on the suite-like production style and lyrical themes of
The-Dream's previous albums. His lyrics are characterized by arrogance and swagger, and deal with traditional R&B themes such as love, sex, money, and
infidelity. "Love King" has been noted by music writers for its layered musical elements and detailed production.
</item 23>

<item 24>
The Emancipation of Mimi
The Emancipation of Mimi is the tenth studio album by American singer and songwriter Mariah Carey, released through Island Records on April 12, 2005. "The
Emancipation of Mimi" was considered Carey's "comeback album" by critics and became her highest-selling release in the US in a decade. In composing the album,
the singer collaborated with many songwriters and producers throughout 2004, including Jermaine Dupri, Snoop Dogg, Twista, Nelly, Pharrell Williams, and James
"Big Jim" Wright, many of whom appeared as featured guests on select tracks.
</item 24>

<item 25>
Marcia Griffiths & Friends
Marcia Griffiths & Friends is a studio album by a Jamaican reggae female singer, Marcia Griffiths, released on October 30, 2012, under VP Records. No other
female vocalist has charted hits in as wide a range of styles in the genre, and the album was released as a tribute to this great lady, Marcia Griffiths, a one
of a kind of performer with a truly unique history in the music. Penthouse productions presents the album as two CD collection "Marcia Griffiths & Friends",
with 38 duets recorded in collaboration with the label.
</item 25>

<item 26>
Cold Turkey
"Cold Turkey" is a song written by John Lennon, released as a single in 1969 by the Plastic Ono Band on Apple Records, catalogue Apples 1001 in the United
Kingdom, Apple 1813 in the United States. It is the second solo single issued by Lennon, and it peaked at number 30 on the "Billboard" Hot 100 and number 14 on
the UK Singles Chart. The song's first appearance on an album was "Live Peace in Toronto 1969" where the song had been performed live on 13 September 1969 with
Lennon reading the lyrics off a clip-board.
</item 26>

<item 27>
Way Out Here (song)
"Way Out Here" is a song co-written and recorded by American country music singer Josh Thompson. It was released in March 2010 as the second single and title
track from his debut album of the same name. Thompson co-wrote the song with David Lee Murphy and Casey Beathard.
</item 27>

<item 28>
Let There Be Love (1953 Joni James album)
Let There Be Love is Joni James debut album, recorded in 1953 and released by MGM Records at the end of the year. It was released in a four-disc 10-inch 78-rpm
record box, in both a two-disc 7-inch 45-rpm extended-play foldout album and a four-disc 45-rpm regular-play box and on a 10-inch 33⅓-rpm album. The serial
number, 222, coincidentally included James's lucky number, "22," which appeared in many of her record serial numbers all over the world.br
</item 28>

<item 29>
Pure BS
Pure BS is the fourth studio album by American country music artist Blake Shelton, released in 2007 on Warner Bros. Records Nashville. It produced the singles
"Don't Make Me" and "The More I Drink". The album was re-released in 2008 with three bonus tracks, one of which — a cover of Michael Bublé's "Home" — was
released as a single, becoming Shelton's fourth Number One country hit. Of the eleven tracks, Shelton co-wrote three. The album has been certified Gold by RIAA.
</item 29>

<item 30>
My Moment (Rebecca Black song)
"My Moment" is a song by American recording artist Rebecca Black. It is a self-empowerment follow-up song to her first single "Friday", addressed to the
"haters" who criticized her previous release. The song was written and produced by Brandon "Blue" Hamilton and Quinton Tolbert, and co-produced by Charlton
Pettus. It was released on the iTunes Store under the label RB Records as Black's second single on July 19, 2011. RB Records was established by Black herself,
after disputes over ownership and distribution of her previous single, "Friday".
</item 30>

<item 31>
Cry Me a River (Justin Timberlake song)
As the blonde woman returns, he follows her around the house and hides in a closet as she showers. He gets closer to her and touches the glass surrounding the
shower. The blonde woman senses someone in the room and turns around, but Timberlake is gone. She leaves the bathroom and goes into her bedroom, where the video
he made with his new lover plays on the television.
</item 31>

<item 32>
Joey (Concrete Blonde song)
``Joey ''is the ninth track from Concrete Blonde's third and most successful album Bloodletting. The song was released in 1990 and was written and sung by
Johnette Napolitano. One interpretation is that the song is about a photographer (Joey Mas) who is in love with alcohol. Napolitano mentioned in her book Rough
Mix that the song was written about her relationship with Marc Moreland of the band Wall of Voodoo (who would eventually die of kidney failure following a liver
transplant). The song was written in a cab on the way to a photo studio in Philadelphia; it was the last vocal recorded on the album due to Napolitano's
reluctance to record the lyrics, which were hard for her to deal with.
</item 32>

<item 33>
Be the One (album)
Be the One is the second studio album by Jackie Jackson, released on September 9, 1989. The musicians included Paul Jackson, Jr., Jeff Lorber, Robert Brookins
and Gerald Albright.
</item 33>

<item 34>
All by Myself
``All by Myself ''is a song by American artist Eric Carmen released in 1975. The verse is based on the second movement (Adagio sostenuto) of Sergei
Rachmaninoff's Piano Concerto No. 2 in C minor, Opus 18. The chorus is borrowed from the song`` Let's Pretend'', which Carmen wrote and recorded with the
Raspberries in 1972.
</item 34>

<item 35>
She's Out of My Life
``She's Out of My Life ''is a song written by American songwriter Tom Bahler and performed by American recording artist Michael Jackson. Although it has been
claimed that Bahler wrote the song about Karen Carpenter, Bahler stated,`` The fact is, I had already written that song by the time Karen and I became romantic.
That song was written more about Rhonda Rivera... Rhonda and I had been together for two years, and it was after we broke up that I started dating Karen.'' The
song has been covered by a variety of artists, including Patti LaBelle, Ginuwine, 98 °, S Club 7, Barbara Mandrell, Daniel Evans, Nina, Willie Nelson, Josh
Groban, and Karel Gott.
</item 35>

<item 36>
A Day in the Life (Jane Siberry album)
A Day in the Life is an album by Jane Siberry, released in 1997. It was the second release on her own Sheeba Records label after leaving Reprise.
</item 36>

<item 37>
Closer (Josh Groban album)
Closer is the second studio album by vocalist Josh Groban, released in November 2003. Much like his first studio album, half of this album's songs are sung in
English, with the remainder sung in various other languages (Italian, Spanish and French). "Closer" was the top selling classical album of the 2000s in the US,
according to Nielsen SoundScan.
</item 37>

<item 38>
Big Girls Don't Cry (Lynn Anderson song)
"Big Girls Don't Cry" is a single by American country music artist Lynn Anderson. Released in July 1968, it was the first single from her album "Big Girls Don't
Cry". The song peaked at number 12 on the "Billboard" Hot Country Singles chart. It also reached number 1 on the "RPM" Country Tracks chart in Canada.
</item 38>

<item 39>
Apple Records
Apple Records is a record label founded by the Beatles in 1968 as a division of Apple Corps Ltd. It was initially intended as a creative outlet for the Beatles,
both as a group and individually, plus a selection of other artists including Mary Hopkin, James Taylor, Badfinger, and Billy Preston. In practice, the roster
had become dominated by the mid-1970s with releases of the former Beatles as solo artists. Allen Klein managed the label from 1969 to 1973, then it was managed
by Neil Aspinall on behalf of the Beatles and their heirs. Aspinall retired in 2007 and was replaced by Jeff Jones.
</item 39>

<item 40>
Catch You
"Catch You" is a song by the British recording artist Sophie Ellis-Bextor for her third album, "Trip the Light Fantastic" (2007). It was written by Cathy
Dennis, Rhys Barker and Greg Kurstin and produced by Kurstin. It was released as the album's first single on 19 February 2007. "Catch You" is a pop rock song
and talks about Bextor chasing the guy that she wants.
</item 40>

<item 41>
I'll Cry If I Want To
I'll Cry If I Want To was the debut album of Lesley Gore. The album included her hit singles "It's My Party" and its follow-up, "Judy's Turn to Cry". The album
was rushed out after "It's My Party" became a big hit, and the songs are mostly about crying, linking to the hit single's first line "It's my party and I'll cry
if I want to", incorporating songs with titles such as "Cry", "Just Let Me Cry" and "Cry and You Cry Alone". Besides the hit singles, the album included pop
standards such as "Misty", "Cry Me a River" and "What Kind of Fool Am I?". The album reached #24 on the "Billboard" 200. Edsel Records released the album on
Compact Disc in 2000 in combination with Gore's second album, "Lesley Gore Sings of Mixed-Up Hearts". The album was named the 181st best album of the 1960s by
"Pitchfork".
</item 41>

<item 42>
Picture (song)
``Picture ''is a duet written by American music artists Kid Rock and Sheryl Crow, released on November 12, 2002 as the fourth single and ninth track from Kid
Rock's 2001 album Cocky. The original recording on the album is performed by Kid Rock and Sheryl Crow. Rock re-recorded the song for the radio with alternative
country singer Allison Moorer because Atlantic was initially unable to get the rights from Crow's label to release the album version as a single. When the
Moorer version was released, some radio stations began playing the Crow version instead, leading Billboard to credit the song variously to Kid Rock featuring
Sheryl Crow or Allison Moorer. The song was a commercial and critical success and was nominated for Vocal Event of The Year at the 2003 Country Music
Association awards.
</item 42>

<item 43>
Out of the Woods (song)
The accompanying music video directed by Joseph Kahn premiered on Dick Clark's New Year's Rockin 'Eve with Ryan Seacrest on ABC on December 31, 2015. It marked
Swift's and Kahn's fourth collaboration in 1989 following ``Blank Space '',`` Bad Blood'' and ``Wildest Dreams ''. The video was filmed on location in New
Zealand in the mountains of Queenstown and on Bethells Beach. During the filming, a severe storm struck, causing trees to fall around them. After evacuating,
filming resumed a week later.
</item 43>

<item 44>
Beyoncé
The feminism and female empowerment themes on Beyoncé's second solo album B'Day were inspired by her role in Dreamgirls and by singer Josephine Baker. Beyoncé
paid homage to Baker by performing "Déjà Vu" at the 2006 Fashion Rocks concert wearing Baker's trademark mini-hula skirt embellished with fake bananas.
Beyoncé's third solo album I Am... Sasha Fierce was inspired by Jay Z and especially by Etta James, whose "boldness" inspired Beyoncé to explore other musical
genres and styles. Her fourth solo album, 4, was inspired by Fela Kuti, 1990s R&B, Earth, Wind & Fire, DeBarge, Lionel Richie, Teena Marie with additional
influences by The Jackson 5, New Edition, Adele, Florence and the Machine, and Prince.
</item 44>

<item 45>
Because (Beatles song)
"Because" is a song written by John Lennon (credited to Lennon–McCartney) and recorded by the English rock band the Beatles. It was released on their 1969 album
"Abbey Road", immediately preceding the extended medley on side two of the record. It features a prominent three-part vocal harmony by Lennon, Paul McCartney,
and George Harrison, recorded three times to make nine voices in all.
</item 45>

<item 46>
Just Don't Want to Be Lonely
``Just Do n't Want to Be Lonely ''is a song written by Bobby Eli, John Freeman and Vinnie Barrett, originally recorded in 1973 by Ronnie Dyson and popularized
internationally by The Main Ingredient. Dyson's version reached No. 60 in the US Pop chart, No. 30 Adult Contemporary, and No. 29 in the US R&B chart. Its
flipside was`` Point of No Return,'' a song written by Tom Bell & Linda Creed.
</item 46>

<item 47>
Beyoncé
The album earned Beyoncé a then record-tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance for
"Dangerously in Love 2", Best R&B Song and Best Rap/Sung Collaboration for "Crazy in Love", and Best R&B Performance by a Duo or Group with Vocals for "The
Closer I Get to You" with Luther Vandross.
</item 47>

<item 48>
Turn Me On (Mark Dinning song)
``Turn Me On ''Single by Norah Jones from the album First Sessions / Come Away with Me Released 2003 Format CD single Recorded 2002 Genre Jazz, pop Length 2: 34
Label Blue Note Songwriter (s) John D. Loudermilk Producer (s) Lee Alexander, Norah Jones Norah Jones singles chronology`` Come Away with Me'' (2003) ``Turn Me
On ''(2003)`` Sunrise'' (2004) ``Come Away with Me ''(2003)`` Turn Me On'' (2004) ``Sunrise ''(2004)
</item 48>

<item 49>
Just Be Free
Just Be Free is a demo album released by Warlock Records featuring music recorded by American singer Christina Aguilera. After finishing her run on "The New
Mickey Mouse Club", a then fifteen-year-old Aguilera began recording the album with New Jersey-based producers Roberts Alleca and Michael Brown. The pair gave
Aguilera the opportunity to use a recording studio and presented her with demo music with the understanding that they could use the material for their own
purpose, but also claiming they would not commercially release the recordings. Musically, the album consisted of dance style tracks as well as ballads, and saw
Aguilera performing in Spanish language songs. The record was conceived to showcase Aguilera's vocals in an effort to reach out to record labels, a venture
which actually backfired after the recordings were not very well received among critics. Six years after the completion of the album and Aguilera had achieved
mainstream success, Brown and Allecca released the record and "Just Be Free" has sold over 128,000 copies in the United States.
</item 49>

<item 50>
Leave (Get Out)
"Leave (Get Out)" was written by Soulshock, Kenneth Karlin, Alex Cantrell and Phillip "Whitey" White of The Trackheads, while production and arrangement was
helmed by Soulshock & Karlin. The song was recorded at Soulpower Studios and Westlake Studios in Los Angeles, California. Soulshock also mixed the song at
Soulpower Studios and provided all the instruments with Karlin. The guitars, however, were performed by Eric Jackson and Sean Hurley. "Leave (Get Out)" was
released as JoJo's debut single on February 24, 2004, through Blackground Records, via digital download and physical single. The single released in the United
States included the song and a b-side, "Not That Kinda Girl". On June 21, 2004, the song was released to European markets in CD and maxi single formats. The
song was released in the United Kingdom and Ireland on August 30, 2004 as a CD single and digital download.
</item 50>

<item 51>
The Story (song)
``The Story ''is a song released as a single by American folk rock singer Brandi Carlile, written by Phil Hanseroth, from her 2007 album The Story. It was
featured in Grey's Anatomy in 2007 and is on Grey's Anatomy Soundtrack album 3 (released September 11).
</item 51>

<item 52>
Beyoncé
Following the disbandment of Destiny's Child in June 2005, she released her second solo album, B'Day (2006), which contained hits "Déjà Vu", "Irreplaceable",
and "Beautiful Liar". Beyoncé also ventured into acting, with a Golden Globe-nominated performance in Dreamgirls (2006), and starring roles in The Pink Panther
(2006) and Obsessed (2009). Her marriage to rapper Jay Z and portrayal of Etta James in Cadillac Records (2008) influenced her third album, I Am... Sasha Fierce
(2008), which saw the birth of her alter-ego Sasha Fierce and earned a record-setting six Grammy Awards in 2010, including Song of the Year for "Single Ladies
(Put a Ring on It)". Beyoncé took a hiatus from music in 2010 and took over management of her career; her fourth album 4 (2011) was subsequently mellower in
tone, exploring 1970s funk, 1980s pop, and 1990s soul. Her critically acclaimed fifth studio album, Beyoncé (2013), was distinguished from previous releases by
its experimental production and exploration of darker themes.
</item 52>

<item 53>
The Broadway Album
The Broadway Album is the twenty-fourth studio album by director, composer, actress and singer Barbra Streisand, released by Columbia Records on November 5,
1985. Consisting mainly of classic show tunes, the album marked a major shift in Streisand's career. She had spent ten years appearing in musicals and singing
standards on her albums in the 1960s. Beginning with the album "Stoney End" in 1971 and ending with the album "Emotion" in 1984, Streisand sang mostly rock,
pop, folk, and disco-oriented songs for Columbia records. Noted Broadway composer Stephen Sondheim personally penned additional lyrics for the songs "Putting It
Together" and "Send in the Clowns" on request of the singer. The album, originally released on the Columbia label and subsequently re-released by Columbia and
Sony Records, was a critical and commercial success. First certified gold by the RIAA on January 13, 1986, it reached four times platinum on January 31, 1995.
</item 53>

<item 54>
A Perfect Sky
"A Perfect Sky" is Bonnie Pink's twenty-fifth single and first from the album "Thinking Out Loud". The single was released under the Warner Music Japan label on
June 28, 2006.
</item 54>

<item 55>
...Baby One More Time (song)
In 2011,``... Baby One More Time'' was voted the best music video of the 1990s. It has been featured on all of her greatest hits and other compilation albums.
</item 55>

<item 56>
I Guess I'll Have to Cry, Cry, Cry
"I Guess I'll Have to Cry, Cry, Cry" is a song written and performed by James Brown. Released as a single in 1968, it charted #15 R&B and #55 Pop. The Wailers
recorded a reggae version of the song under the title "My Cup" on their 1970 album "Soul Rebels".
</item 56>

<item 57>
...Baby One More Time (song)
It has been featured on all of her greatest hits and other compilation albums.
</item 57>

<item 58>
Roberta Flack
On her own, Flack scored her second # 1 hit in 1973, ``Killing Me Softly with His Song ''written by Charles Fox and Norman Gimbel, and originally performed by
Lori Lieberman. It was awarded both Record of the Year and Best Pop Vocal Performance, Female at the 1974 Grammy Awards. Its parent album was Flack's biggest -
selling disc, eventually earning double platinum certification. In 1974, Flack released`` Feel Like Makin 'Love,'' which became her third and final # 1 hit to
date on the Hot 100. That same year, Flack sang the lead on a Sherman Brothers song called ``Freedom '', which featured prominently at the opening and closing
of the movie Huckleberry Finn.
</item 58>

<item 59>
The End (Beatles song)
All four Beatles have a solo in ``The End '', including a Ringo Starr drum solo. Starr disliked solos; he preferred to cater drumwork to whoever sang in a
particular performance. The take in which he performed the solo originally had guitar and tambourine accompaniment, but other instruments were muted during
mixing giving the effect of a drum solo. The additional instruments were restored for a remix on the Anthology 3 compilation album. The drum solo was also later
used at the beginning of`` Get Back'' on the 2006 album Love.
</item 59>

<item 60>
Over the Rainbow
``Somewhere Over the Rainbow ''Single by Ariana Grande Released June 6, 2017 (2017 - 06 - 06) Format Digital download Genre Pop Length 4: 32 Label Republic
Producer (s) E.Y. Harburg Harold Arlen Ariana Grande singles chronology`` Heatstroke'' (2017) ``Somewhere Over the Rainbow ''(2017)`` No Tears Left to Cry''
(2018)
</item 60>

<item 61>
Suga Mama
The accompanying music video for "Suga Mama" was released to British music channels in April 2007. It was shot in black-and-white and was co-directed by Melina
Matsoukas alongside Knowles for the B'Day Anthology Video Album, which was released the same month; "Suga Mama" was one of eight videos shot in two weeks for
the video album. It begins with Knowles sitting in a chair, wearing men's clothing and smoking a cigar. She gets up and begins to pole dance. The remainder of
the video presents Knowles dancing on top of a sugar cube, dancing with backing dancers whose faces are partially concealed, lying in a circle of light, and
riding a mechanical bull. Knowles said she is meant to "slowly become a woman" during the video, adding "Well, a sexier woman – I'm always a woman."Knowles
rehearsed the pole dancing using two ballet bars, which was when it was decided to add a pole above her head to form an arc. Though she is from Texas, she had
never previously been on mechanical bull.
</item 61>

<item 62>
I'll Cry If I Want To
I'll Cry If I Want To was the debut album of Lesley Gore. The album included her hit singles ``It's My Party ''and its follow - up,`` Judy's Turn to Cry''. The
album was rushed out after ``It's My Party ''became a big hit, and the songs are mostly about crying, linking to the hit single's first line`` It's my party and
I'll cry if I want to'', incorporating songs with titles such as ``Cry '',`` Just Let Me Cry'' and ``Cry and You Cry Alone ''. Besides the hit singles, the
album included pop standards such as`` Misty'', ``Cry Me a River ''and`` What Kind of Fool Am I?''. The album reached # 24 on the Billboard 200. Edsel Records
released the album on Compact Disc in 2000 in combination with Gore's second album, Lesley Gore Sings of Mixed - Up Hearts. The album was named the 181st best
album of the 1960s by Pitchfork.
</item 62>

<item 63>
Beyoncé
The album earned Beyoncé a then record - tying five awards at the 46th Annual Grammy Awards; Best Contemporary R&B Album, Best Female R&B Vocal Performance
for`` Dangerously in Love 2'', Best R&B Song and Best Rap / Sung Collaboration for ``Crazy in Love '', and Best R&B Performance by a Duo or Group with Vocals
for`` The Closer I Get to You'' with Luther Vandross. During the ceremony, she performed with Prince.
</item 63>

<item 64>
Mama's Broken Heart
"Mama's Broken Heart" is a song recorded by American country music artist Miranda Lambert. It was released on January 14, 2013 as the fourth single from
Lambert's album, "Four the Record" (2011). "Mama's Broken Heart" was written by Brandy Clark, Shane McAnally and Kacey Musgraves, and is about a woman losing
control after a break-up and ignoring her mother's advice on dealing with such a situation.
</item 64>

<item 65>
Don't Stop Believin'
``Do n't Stop Believin '''was recorded by the cast of American television series, Glee. It is the first single released from the soundtrack of the series, Glee:
The Music, Volume 1 and was performed on the first episode of the initial season,`` Pilot''. A portion of the song was performed again in the episode ``The
Rhodes Not Taken ''. A second version was performed by the cast in the first season's finale episode,`` Journey to Regionals'', for the glee club's Regionals
competition; it is included in the EP soundtrack, Glee: The Music, Journey to Regionals. A third version was performed by Lea Michele as Rachel Berry in the
nineteenth episode of the fourth season of the show, ``Sweet Dreams ''; it was released as a single April 23, 2013. A fourth version was performed in the 2014
episode`` New Directions''. The Glee arrangement was adapted from Petra Haden's version. The ``Regionals Version ''earned a nomination for Grammy Award for Best
Pop Performance by a Duo or Group with Vocals for the 2011 ceremony.
</item 65>

<item 66>
Feelin' the Same Way
"Feelin' the Same Way" is a name of a song by Norah Jones released on her debut album "Come Away with Me". It was written by the songwriter Lee Alexander. The
song charted at number 72 on the UK Singles Chart, but it was not as successful as its successor, "Come Away with Me". The song was the second single released
from "Come Away with Me".
</item 66>

<item 67>
Ring the Alarm
"Ring the Alarm" is a song recorded by American singer Beyoncé for her second studio album, "B'Day" (2006). It was written by Knowles, Kasseem "Swizz Beatz"
Dean and Sean Garrett. Columbia Records released "Ring the Alarm" as the second single from "B'Day" in the United States on October 17, 2006, while
"Irreplaceable" (2006) was serviced as the album's second international and third US single. The song's development was motivated by Knowles' role in the
Broadway musical adaptation "Dreamgirls" (2006). The cover art of "Ring the Alarm" proved controversial because Knowles used alligators during the photography
session. PETA declared that Knowles' posing with a baby alligator was arguably abusive to an animal.
</item 67>

<item 68>
Madonna (entertainer)
Madonna's emergence occurred during the advent of MTV; Chris Nelson from The New York Times spoke of pop artists like Madonna saying, "MTV, with its almost
exclusively lip-synched videos, ushered in an era in which average music fans might happily spend hours a day, every day, watching singers just mouth the
words." The symbiotic relationship between the music video and lip-syncing led to a desire for the spectacle and imagery of the music video to be transferred to
live stage shows. He added, "Artists like Madonna and Janet Jackson set new standards for showmanship, with concerts that included not only elaborate costumes
and precision-timed pyrotechnics but also highly athletic dancing. These effects came at the expense of live singing." Thor Christensen of The Dallas Morning
News commented that while Madonna earned a reputation for lip-syncing during her 1990 Blond Ambition World Tour, she has subsequently reorganized her
performances by "stay[ing] mostly still during her toughest singing parts and [leaves] the dance routines to her backup troupe ... [r]ather than try to croon
and dance up a storm at the same time."
</item 68>

<item 69>
Madonna (entertainer)
Madonna was criticized for her performance of "Like a Virgin" at the first 1984 MTV Video Music Awards (VMA). She appeared on stage atop a giant wedding cake,
wearing a wedding dress and white gloves. The performance is noted by MTV as an iconic moment in VMA history. In later years, Madonna commented that she was
terrified of the performance. The next hit was "Material Girl" promoted by her video, a mimicry of Marilyn Monroe's performance of the song "Diamonds Are a
Girl's Best Friend" from the 1953 film Gentlemen Prefer Blondes. While filming this video, Madonna started dating actor Sean Penn. They married on her birthday
in 1985. Like a Virgin was certified diamond by the Recording Industry Association of America and sold more than 25 million copies worldwide. In February 1984,
according to the film director Sir Richard Attenborough, Madonna auditioned at the Royale Theatre on Broadway for a dance role in his movie version of A Chorus
Line using her birth-name of Ciccone, but he rejected her.
</item 69>

<item 70>
Killing Me Softly with His Song
According to Lori Lieberman, who performed the original recording in 1971, the song was born of a poem she wrote after experiencing a strong reaction to the Don
McLean song ``Empty Chairs '', writing some poetic ideas on a napkin at the Troubadour Club after seeing McLean perform the song, then related this information
to Gimbel, who took her feelings and put them into words. Then Gimbel passed the words to Fox, who set them to music.
</item 70>

<item 71>
Beyoncé
She has also received the Legend Award at the 2008 World Music Awards and the Billboard Millennium Award at the 2011 Billboard Music Awards.
</item 71>

<item 72>
Body Talk Pt. 2
Body Talk Pt. 2 is the sixth studio album by Swedish recording artist Robyn. It was released on 6 September 2010, by Konichiwa Records. The album is the second
part of the "Body Talk" trilogy, which consists of three mini-albums, all released during 2010. Robyn started working on songs for the album when "Body Talk Pt.
1" (2010) was still in development, and she collaborated with Klas Åhlund, Kleerup, Savage Skulls, Diplo, Snoop Dogg and Niggaracci. Musically, the songs on
"Body Talk Pt. 2" are upbeat and a mixture between electro, house, hip hop and disco.
</item 72>

<item 73>
Is She Really Going Out with Him?
``Is She Really Going Out with Him? ''is the first single released by British musician Joe Jackson in September 1978. The track, which was to achieve greater
commercial success when reissued in 1979, was included on Jackson's debut album, Look Sharp!.
</item 73>

<item 74>
Stevie Wonder
Wonder was put in the care of producer and songwriter Clarence Paul, and for a year they worked together on two albums. Tribute to Uncle Ray was recorded first,
when Wonder was still 11 years old. Mainly covers of Ray Charles's songs, it included a Wonder and Paul composition, ``Sunset ''. The Jazz Soul of Little Stevie
was recorded next, an instrumental album consisting mainly of Paul's compositions, two of which,`` Wondering'' and ``Session Number 112 '', were co-written with
Wonder. Feeling Wonder was now ready, a song,`` Mother Thank You'', was recorded for release as a single, but then pulled and replaced by the Berry Gordy song
``I Call It Pretty Music, But the Old People Call It the Blues ''as his début single; released summer 1962, it almost broke into the Billboard 100, spending one
week of August at 101 before dropping out of sight. Two follow - up singles,`` Little Water Boy'' and ``Contract on Love '', both had no success, and the two
albums, released in reverse order of recording -- The Jazz Soul of Little Stevie in September 1962 and Tribute to Uncle Ray in October 1962 -- also met with
little success.
</item 74>

<item 75>
She's a Rainbow
``She's a Rainbow ''Single by the Rolling Stones from the album Their Satanic Majesties Request B - side`` 2000 Light Years from Home'' Released November 1967
(1967 - 11) (US single) 8 December 1967 (UK album) Format 7 - inch single Recorded 16 May 1967 Studio Olympic,
</item 75>

<item 76>
Beyoncé
Beyoncé's first solo recording was a feature on Jay Z's "'03 Bonnie & Clyde" that was released in October 2002, peaking at number four on the U.S. Billboard Hot
100 chart. Her first solo album Dangerously in Love was released on June 24, 2003, after Michelle Williams and Kelly Rowland had released their solo efforts.
The album sold 317,000 copies in its first week, debuted atop the Billboard 200, and has since sold 11 million copies worldwide. The album's lead single, "Crazy
in Love", featuring Jay Z, became Beyoncé's first number-one single as a solo artist in the US. The single "Baby Boy" also reached number one, and singles, "Me,
Myself and I" and "Naughty Girl", both reached the top-five.
</item 76>

<item 77>
Back to Black
Back to Black is the second and final studio album by English singer and songwriter Amy Winehouse, released on 27 October 2006 by Island Records. Winehouse
predominantly based the album on her tumultuous relationship with then-ex-boyfriend and future husband Blake Fielder-Civil, who temporarily left her to pursue
his previous ex-girlfriend. Their short-lived separation spurred her to create an album that explores the themes of guilt, grief, infidelity and heartbreak in a
relationship.
</item 77>

<item 78>
Michelle (song)
``Michelle ''is a love ballad by the Beatles, composed principally by Paul McCartney, with the middle eight co-written with John Lennon. It is featured on their
Rubber Soul album, released in December 1965. The song is unusual among Beatles recordings in that some of its lead vocals are in French, although`` Paperback
Writer'' contains the backing vocals ``Frère Jacques ''.`` Michelle'' won the Grammy Award for Song of the Year in 1967 and has since become one of the best
known and most often recorded of all Beatles songs.
</item 78>

<item 79>
We Got Hood Love
"We Got Hood Love" (or simply "Hood Love") is a song performed by American R&B recording artist Mary J. Blige and features American singer Trey Songz. It was
released as the third American (fourth overall) and last single from her ninth studio album, "Stronger with Each Tear". The song was originally sung with Blige
& Johnta Austin.
</item 79>

<item 80>
Super Bowl XLVII halftime show
The Super Bowl XLVII halftime show occurred on February 3, 2013 at the Mercedes - Benz Superdome in New Orleans as part of Super Bowl XLVII and featured
American entertainer Beyoncé with special guests Kelly Rowland and Michelle Williams from Destiny's Child. The show was produced by Ricky Kirshner and directed
by Hamish Hamilton. It received acclaim from music critics who commented that Beyoncé once more proved her abilities during live performances. It became the
then second most watched show in Super Bowl history by garnering 110.8 million viewers. The performance, and the stadium blackout that followed, generated more
than 299,000 tweets per minute, making it the then second most tweeted moment in the history of Twitter. This would be the first Pepsi sponsored halftime show
since Prince's performance in Super Bowl XLI.
</item 80>

<item 81>
Something to Sing About (2000 film)
Something to Sing About is a 2000 American Christian drama film directed by Charlie Jordan, and starring Irma P. Hall, Darius McCrary, Kirk Franklin, Tamera
Mowry, Rashaan Nall, and Helen Martin. It was produced by John Shepherd of World Wide Pictures. The storyline revolves around a young man, Tommy, an ex-convict
who is trying to make a more fulfilling life for himself. It was the last film appearance for theater, film and television actress Helen Martin.
</item 81>

<item 82>
Beyoncé
A self-described "modern-day feminist", Beyoncé creates songs that are often characterized by themes of love, relationships, and monogamy, as well as female
sexuality and empowerment. On stage, her dynamic, highly choreographed performances have led to critics hailing her as one of the best entertainers in
contemporary popular music. Throughout a career spanning 19 years, she has sold over 118 million records as a solo artist, and a further 60 million with
Destiny's Child, making her one of the best-selling music artists of all time. She has won 20 Grammy Awards and is the most nominated woman in the award's
history. The Recording Industry Association of America recognized her as the Top Certified Artist in America during the 2000s decade. In 2009, Billboard named
her the Top Radio Songs Artist of the Decade, the Top Female Artist of the 2000s and their Artist of the Millennium in 2011. Time listed her among the 100 most
influential people in the world in 2013 and 2014. Forbes magazine also listed her as the most powerful female musician of 2015.
</item 82>

<item 83>
Destiny's Child
Destiny's Child was an American girl group whose final and best - known line - up comprised Beyoncé Knowles, Kelly Rowland, and Michelle Williams. Formed in
1997 in Houston, Texas, Destiny's Child members began their musical career as Girl's Tyme, formed in 1990, comprising Knowles, Rowland, LaTavia Roberson, and
LeToya Luckett among others. After years of limited success, the quartet were signed in 1997 to Columbia Records and Music World Entertainment as Destiny's
Child. Destiny's Child was launched into mainstream recognition following the release of their best - selling second album, The Writing's on the Wall (1999),
which contained the number - one singles ``Bills, Bills, Bills ''and`` Say My Name''. Despite critical and commercial success, the group was plagued by internal
conflict and legal turmoil, as Roberson and Luckett attempted to split from the group's manager Mathew Knowles, citing favoritism of Knowles and Rowland.
</item 83>

<item 84>
Take My Time
Take My Time is the debut album by UK pop singer Sheena Easton. Released in January 1981, the album reached #17 in the UK and earned her a Gold Disc. Two months
later, a ten track version of the album was released in the USA and Canada as Sheena Easton. The album went gold in the USA and platinum in Canada.
</item 84>

<item 85>
Aretha Franklin
After turning 18, Franklin confided to her father that she aspired to follow Sam Cooke to record pop music. Serving as her manager, C.L. agreed to the move and
helped to produce a two - song demo that soon was brought to the attention of Columbia Records, who agreed to sign her in 1960. Franklin was signed as a ``five
- percent artist ''. During this period, Franklin would be coached by choreographer Cholly Atkins to prepare for her pop performances. Before signing with
Columbia, Sam Cooke tried to persuade Franklin's father to have his label, RCA sign Franklin. He had also been courted by local record label owner Berry Gordy
to sign Franklin and her elder sister Erma to his Tamla label. Franklin's father felt the label was not established enough yet. Franklin's first Columbia
single,`` Today I Sing the Blues'', was issued in September 1960 and later reached the top ten of the Hot Rhythm & Blues Sellers chart.
</item 85>

<item 86>
Empire State of Mind
The song originally featured Hunte on the hook, but when Hunte and Sewell-Ulepic were asked if they thought anyone else would be more appropriate for the
chorus, Hunte suggested Keys. Mary J. Blige was also considered for the part, but Keys was chosen after Jay-Z heard the song's piano loop. "Empire State of
Mind" contains songwriting contributions from Keys and Shux. The song was described by critics as an "orchestral rap ballad" with "crashing piano chords" and a
"soaring" hook. It contains references to various locations in New York and its famous residents, while describing the city's essence. Profanity is present
throughout the song and, although it is usually included during live performances, it was omitted during the performance at Game 2 of the 2009 World Series.
</item 86>

<item 87>
I'm Gonna Love You Through It
``I'm Gonna Love You Through It ''is a song written by Ben Hayslip, Sonya Isaacs and Jimmy Yeary and recorded by American country music artist Martina McBride.
It was released in July 2011 as the second single from her album Eleven. On November 30, 2011, the song received a nomination at the 54th Grammy Awards for Best
Country Solo Performance.
</item 87>

<item 88>
Beyoncé
At the 57th Annual Grammy Awards in February 2015, Beyoncé was nominated for six awards, ultimately winning three: Best R&B Performance and Best R&B Song for
"Drunk in Love", and Best Surround Sound Album for Beyoncé. She was nominated for Album of the Year but the award was won by Beck for his Morning Phase album.
In August, the cover of the September issue of Vogue magazine was unveiled online, Beyoncé as the cover star, becoming the first African-American artist and
third African-American woman in general to cover the September issue. She headlined the 2015 Made in America festival in early September and also the Global
Citizen Festival later that month. Beyoncé made an uncredited featured appearance on the track "Hymn for the Weekend" by British rock band Coldplay, on their
seventh studio album A Head Full of Dreams (2015), which saw release in December. On January 7, 2016, Pepsi announced Beyoncé would perform alongside Coldplay
at Super Bowl 50 in February. Knowles has previously performed at four Super Bowl shows throughout her career, serving as the main headliner of the 47th Super
Bowl halftime show in 2013.
</item 88>

<item 89>
One Last Time (Ariana Grande song)
"One Last Time" is a song recorded by American singer Ariana Grande for her second studio album "My Everything". It was written by David Guetta, Savan Kotecha,
Giorgio Tuinfort, Rami Yacoub, and Carl Falk. The song was produced by the latter two, with Tuinfort serving as a co-producer and Ilya serving both as a
co-producer and vocal producer. "One Last Time" was first released on the iTunes Store on August 22, 2014 as the second promotional single from the album. On
February 10, 2015, the song was sent to contemporary hit radio as the fifth and final single from the album. A French version of the song featuring French
singer Kendji Girac, alternatively titled "Attends-moi", was released on February 16, 2015 in France, Belgium and Switzerland. It is also included on the deluxe
version of Girac's debut studio album "Kendji" (2015). An Italian version of the song featuring Italian rapper Fedez was released on May 26, 2015 only in Italy.
</item 89>

<item 90>
Tonight You're Mine
Tonight You're Mine is a 1980 album by Eric Carmen. There is speculation that its title was inspired by the opening line in the Shirelles song "Will You Still
Love Me Tomorrow", though this is not confirmed. It peaked at #160 on the "Billboard" album chart. It contained the singles "It Hurts Too Much" (#75 US
"Billboard" Hot 100 and number three in South Africa) and "All For Love".
</item 90>

<item 91>
Spirit If...
Spirit If... is the debut solo album by Broken Social Scene co-founder Kevin Drew. It was released on September 18, 2007. The album is the first in a series
entitled "Broken Social Scene Presents:", with each album in the series being a particular member's solo efforts, assisted by fellow Broken Social Scene
members. Brendan Canning's album "Something for All of Us", the second in the series, was released in 2008.
</item 91>

<item 92>
Crystal Kay
After releasing her debut single "Eternal Memories" (1999) Crystal Kay gained fame for her third studio album, "Almost Seventeen" (2002), which debuted at
number 2 on the Japanese Oricon charts. "Almost Seventeen" eventually sold over 400,000 copies and was certified platinum by the Recording Industry Association
of Japan. Crystal Kay, formerly signed to Epic Records, a sub-label of Sony Music Japan for 12 years, suddenly transferred to Delicious Deli Records, a
sub-label of Universal Music Japan in 2011.
</item 92>

<item 93>
Victim of Romance
Victim of Romance is singer and songwriter Michelle Phillips' first and only solo album, and was released in February 1977 (see 1977 in music). The record was
unsuccessful and Phillips (previously with The Mamas & the Papas) then favored her acting career. The front cover photography was by Terry O'Neill.
</item 93>

<item 94>
I'm Lovin' It (song)
``I'm Lovin 'It ''is a song recorded by American singer - songwriter Justin Timberlake. It was written by Pusha T and produced by The Neptunes.
</item 94>

<item 95>
...Baby One More Time (song)
``... Baby One More Time ''was released on October 23, 1998 through Jive Records. It reached number one in every country it charted in, including the United
Kingdom, where it earned double - platinum certification from the British Phonographic Industry (BPI) and became the country's best - selling song of 1999. The
song is one of the best - selling singles of all time, with over 7 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as
a student from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The
music video was later referenced in the music video of`` If U Seek Amy'' (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit
while wearing pink ribbons in her hair. In 2010, the music video for ``... Baby One More Time ''was voted the third most influential video in the history of pop
music, in a poll held by Jam!.
</item 95>

<item 96>
The One That Got Away (Katy Perry song)
Rob Sheffield from Rolling Stone stated that when Perry sings,' I was June, and you were my Johnny Cash, '`` it's understood that she's thinking of the scrubbed
- up Hollywood version of June and Johnny, from Walk the Line.'' In 2017, the singer revealed that ``The One That Got Away ''was about Josh Groban.
</item 96>

<item 97>
...Baby One More Time (song)
"...Baby One More Time" was released on October 23, 1998 through Jive Records. It reached number one in at least 18 countries, including the United Kingdom,
where it earned double-platinum certification from the British Phonographic Industry (BPI) and became the country's best-selling song of 1999. The song is one
of the best-selling singles of all time, with over 10 million copies sold. An accompanying music video, directed by Nigel Dick, portrays Spears as a student
from a Catholic high school, who starts to daydream that she is singing and dancing around the school, while watching her love interest from afar. The music
video was later referenced in the music video of "If U Seek Amy" (2009), where Spears's fictional daughter is dressed with a similar schoolgirl outfit while
wearing pink ribbons in her hair. In 2010, the music video for "...Baby One More Time" was voted the third most influential video in the history of pop music,
in a poll held by Jam!. In 2011, "...Baby One More Time" was voted by Billboard to be the best music video of the 1990s.
</item 97>

<item 98>
Beyoncé
Beyoncé Giselle Knowles - Carter (/ biːˈjɒnseɪ /; born September 4, 1981) is an American singer, songwriter, performer, and actress. Born and raised in Houston,
Texas, Beyoncé performed in various singing and dancing competitions as a child. She rose to fame in the late 1990s as lead singer of the R&B girl - group
Destiny's Child. Managed by her father, Mathew Knowles, the group became one of the world's best - selling girl groups in history. Their hiatus saw Beyoncé's
theatrical film debut in Austin Powers in Goldmember (2002) and the release of her debut album, Dangerously in Love (2003). The album established her as a solo
artist worldwide, debuting at number one on the US Billboard 200 chart and earning five Grammy Awards, and featured the Billboard Hot 100 number one singles
``Crazy in Love ''and`` Baby Boy''.
</item 98>

<item 99>
June Rochelle
June Rochelle is an American contemporary gospel singer, songwriter, executive media producer, editor, and talent scout from Indianapolis, Indiana. Her music
infuses gospel, soul, pop, r&b, and jazz. Her debut album, "Changing Places", garnered a Grammy ballot. Her next albums are "Play This", and "June Rochelle
Christmas" ' Rochelle is the first African-American to headline ABC's-RTV6 Circle of Lights. She was previously a backing vocalist for Diana Ross and Celine
Dion. June Rochelle is also the founder of "Good Deeds People" a "public-benefit" charity and June Rochelle Media.
</item 99>

<item 100>
Both Sides, Now
``Both Sides, Now ''is a song by Joni Mitchell, and one of her best - known songs. First recorded by Judy Collins in 1967, Collins' version was a top - ten hit
on the U.S. singles chart during the fall of 1968. It subsequently appeared on Mitchell's 1969 album Clouds. Mitchell re-recorded the song in a lush,
orchestrated fashion for her 2000 album Both Sides Now. In April 2000, Mitchell sang the song with a 70 - piece orchestra at the end of an all - star
celebration for her at the Hammerstein Ballroom in New York City.
</item 100>
=== END ITEM id=569f9d4542a546ca ===
