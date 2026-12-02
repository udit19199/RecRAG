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

=== ITEM id=b0cb30d989cd7b95 ===
Gold sentences and facts:
Sentence 0: `` Rip It Up '' was a 1983 single by Scottish post-punk band Orange Juice . It was the second single to be released from their 1982 album of the same name . The song became the band 's only UK top 40 success , reaching no . 8 in the chart . `` Rip It Up '' signalled a departure from the sound of the band 's earlier singles , with Chic - influenced guitars and using a synthesiser to create a more disco - oriented sound .
  Fact 0.0: 'Rip It Up' was a 1983 single by Scottish post-punk band Orange Juice.
  Fact 0.1: 'Rip It Up' was the second single released from Orange Juice's 1982 album of the same name.
  Fact 0.2: 'Rip It Up' became Orange Juice's only UK top 40 success.
  Fact 0.3: 'Rip It Up' reached no. 8 in the chart.
  Fact 0.4: 'Rip It Up' signalled a departure from the sound of the band's earlier singles.
  Fact 0.5: 'Rip It Up' had Chic-influenced guitars.
  Fact 0.6: 'Rip It Up' used a synthesiser to create a more disco-oriented sound.
Sentence 1: `` Rip It Up '' Single by Orange Juice from the album Rip It Up B - side `` Snake Charmer '' `` A Sad Lament '' Released February 1983 Format 7 '' 12 '' Recorded Berwick Street Studios , London Genre Post-punk Label Polydor Songwriter ( s ) Edwyn Collins Producer ( s ) Martin Hayles Orange Juice singles chronology `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' ( 1983 ) `` Flesh of My Flesh '' ( 1983 ) `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' ( 1983 ) `` Flesh of My Flesh '' ( 1983 )
  Fact 1.0: 'Rip It Up' is a single by Orange Juice from the album Rip It Up.
  Fact 1.1: The B-side of 'Rip It Up' is 'Snake Charmer'.
  Fact 1.2: The B-side of 'Rip It Up' is 'A Sad Lament'.
  Fact 1.3: 'Rip It Up' was released in February 1983.
  Fact 1.4: 'Rip It Up' was released in 7-inch and 12-inch formats.
  Fact 1.5: 'Rip It Up' was recorded at Berwick Street Studios, London.
  Fact 1.6: 'Rip It Up' is in the post-punk genre.
  Fact 1.7: 'Rip It Up' was released on the Polydor label.
  Fact 1.8: 'Rip It Up' was songwritten by Edwyn Collins.
  Fact 1.9: 'Rip It Up' was produced by Martin Hayles.
  Fact 1.10: Orange Juice's singles chronology lists 'I Ca n't Help Myself' (1982), 'Rip It Up' (1983) and 'Flesh of My Flesh' (1983).

Retrieved items:
<item 1>
Rip It Up (Orange Juice song)
Track listing ( edit ) Single 7 '' No . Title Writer ( s ) Length 1 . `` Rip It Up '' Edwyn Collins 3 : 51 2 . `` Snake Charmer '' Malcolm Ross 4 : 43 Double 7
'' No . Title Writer ( s ) Length 1 . `` Rip It Up '' Edwyn Collins 2 . `` Snake Charmer '' Malcolm Ross 3 . `` Love Sick '' ( Live ) Edwyn Collins 4 . `` A Sad
Lament '' Edwyn Collins 12 '' No . Title Writer ( s ) Length 1 . `` Rip It Up '' ( Long Version ) Edwyn Collins 2 .
</item 1>

<item 2>
Rip It Up (Orange Juice song)
It marked a departure from their previous guitar - pop based material , instead utilising Chic style guitar - funk and a bubbling Roland TB - 303 synthesiser
bassline , becoming the first chart single to feature the instrument . The song also features a snatch of the guitar riff from `` Boredom '' , a song by
Buzzcocks that featured on their debut Spiral Scratch EP . The riff chimes briefly in , just as Collins namechecks the song in the lyrics claiming that `` ...
and my favourite song is entitled ' Boredom ' . '' Backing vocals on the song were provided by Paul Quinn , the lead singer of fellow Scottish band Bourgie
Bourgie , with whom Collins would later record a single in 1984 , a cover of the Velvet Underground song `` Pale Blue Eyes . '' Music video ( edit ) The video
opens with the band in a futuristic , but cheaply constructed , control room as they sing , dance and operate various controls . The band then watch themselves
on a monitor screen as they walk down a rainy British high street dressed in incongruous , brightly coloured summer clothes .
</item 2>

<item 3>
Let My Love Open the Door
Billboard Hot 100 59 U.S. Cashbox 92 Personnel ( edit ) Pete Townshend : vocals , guitars , synths John `` Rabbit '' Bundrick : `` straight '' keyboards Simon
Phillips : drums Tony Butler : bass guitar Ted Jensen - mastering engineer Covers ( edit ) A version of this song by Luminate appears on The Covers EP . It was
also covered by M. Ward ( for the 2005 Starbucks compilation album , Sweetheart 2005 : Love Songs ) Christian rock group Audio Adrenaline covered this song on
their 1999 album Underdog . Natalie Imbruglia covered the song on her album Male released in 2015 . Great Big Sea covered the song on their 2012 album XX .
Roger Daltrey covered the song in 2015 for a campaign involving Teen Cancer America and First Citizens Bank . A full version was released in February 2016 ,
with all proceeds going to Teen Cancer America . The group Rogue Wave also covered it in `` Cover me '' released in 2017 .
</item 3>

<item 4>
Total Eclipse of the Heart
54 . French would recall : `` I just thought oh well that was great ... I 've ( worked with ) Mike Stock and Matt Aitken and it was a dream come true ... we
tried and I had a great time ... And then about two months later I had a call out of the blue from Mike saying the buzz will not die down on this track so we
're going to re-record the beginning ... and we 're going to re-release it at the beginning of 1995 . '' According to French , her remake of `` Total Eclipse of
the Heart '' became popular in the UK and the US in distinct remixes : `` the slower version was the one that actually took a hold in the UK where originally
they started with the fast one and then decided to go with the ( remix which began ) in the same vein as the Bonnie Tyler version ( and then ) sped up when the
chorus came in ... In the US it was the ( remix ) which was fast all the way through . '' Weekly charts ( edit ) Chart ( 1994 ) Peak position UK Singles (
Official Charts Company ) 54 Chart ( 1995 ) Peak position Australia ( ARIA ) Belgium ( Ultratop 50
</item 4>

<item 5>
The Rolling Stones
live ) / `` Tumbling Dice '' ( live ) `` Anybody Seen My Baby ? '' `` Saint of Me '' / `` Gimme Shelter '' ( live ) `` Out of Control '' `` Do n't Stop '' / ``
Miss You '' ( remix ) `` Streets of Love '' / `` Rough Justice '' `` Rain Fall Down '' `` Biggest Mistake '' / `` Before They Make Me Run '' ( live ) Universal
singles `` Plundered My Soul '' / `` All Down the Line '' `` No Spare Parts '' / `` Before They Make Me Run '' `` Doom and Gloom '' `` One More Shot '' Other
countries `` Let It Bleed '' / `` You Got the Silver '' ( London Japan ) `` Rocks Off '' / `` Sweet Virginia '' ( Japan ) `` Star Star '' / `` Doo Doo Doo Doo
Doo ( Heartbreaker ) '' ( France , Germany ) The Rolling Stones album discography UK & US releases 1964 -- 1967 UK releases The Rolling Stones ( 1964 ) The
Rolling Stones No.
</item 5>

<item 6>
Freaky Friday (song)
`` Get Back Up '' `` Ai n't Thinkin ' ' Bout You '' `` Champion '' `` My Last '' `` One Night Stand '' `` Best Love Song '' `` Pot of Gold '' `` Body 2 Body ''
`` Better with the Lights Off '' `` International Love '' `` Another Round '' `` Why Stop Now '' `` Birthday Cake ( Remix ) '' `` Right by My Side '' `` Take It
to the Head '' `` I Can Only Imagine '' `` Put It Down '' `` Algo Me Gusta de Ti '' `` Celebration '' `` Ready '' `` As Your Friend '' `` For the Road '' ``
Beat It '' `` Sweet Serenade '' `` Show Me '' `` Main Chick '' `` Hold You Down '' `` Only '' `` Post to Be '' `` Waves ( Robin Schulz Remix ) '' `` Hotel '' ``
Private Show '' `` Five More Hours '' `` You Changed Me '' `` Do It Again '' `` How Many Times '' `` Fun '' `` All Eyes on You '' `` Body on Me '' `` Moses ''
`` Play No Games '' `` Player '' `` Sorry '' `` Gold Slugs '' `` Paradise '' `` Drifting '' `` Wishing '' `` Something New '' `` I 'm the Man ( Remix ) '' `` No
Romeo No
</item 6>

<item 7>
Rip It Up (Orange Juice song)
8 in the chart . `` Rip It Up '' signalled a departure from the sound of the band 's earlier singles , with Chic - influenced guitars and using a synthesiser to
create a more disco - oriented sound . The song was sampled in 2009 by British soul singer Beverley Knight on her song `` In Your Shoes '' from the album 100 %
. In 2014 , NME ranked it at number 216 in its list of The 500 Greatest Songs of All Time . It was also included by Pitchfork at number 157 in a list of The
Best 200 Songs of the 1980s . Contents ( hide ) 1 Recording and influences 2 Music video 3 UK single release 3.1 Track listing 4 Chart positions 5 References 6
External links Recording and influences ( edit ) Roland TB - 303 The song was recorded as part of the sessions for Orange Juice 's second studio album and would
go on to become the title track of said album .
</item 7>

<item 8>
Rip It Up (Orange Juice song)
`` Rip It Up '' ( Long Version ) Edwyn Collins 2 . `` A Sad Lament '' ( Long Version ) Edwyn Collins Chart positions ( edit ) Chart ( 1983 ) Peak position UK
Singles Chart 8 New Zealand Singles Chart 42 References ( edit ) Jump up ^ http://www.rocklistmusic.co.uk/nme_500_greatest_songs_2014.htm Jump up ^
http://pitchfork.com/features/lists-and-guides/9700-the-200-best-songs-of-the-1980s/?page=3 ^ Jump up to : `` Buzzcocks : Boredom / Orange Juice : Rip It Up ''
. Stylus Magazine . 25 August 2004 . Retrieved 26 May 2013 . ^ Jump up to : `` Orange Juice - Rip It Up 12 '' . Discogs . Retrieved 26 May 2013 . Jump up ^ ``
Orange Juice - Rip It Up '' . Discogs . Retrieved 26 May 2013 . Jump up ^ `` Orange Juice - Rip It Up '' . Discogs . Retrieved 26 May 2013 .
</item 8>

<item 9>
For What It's Worth
If I Could Turn Back Time '' `` Just Like Jesse James '' 1990s `` Heart of Stone '' `` You Would n't Know Love '' `` Baby I 'm Yours '' `` The Shoop Shoop Song
( It 's in His Kiss ) '' `` Love and Understanding '' `` Save Up All Your Tears '' `` Love Hurts '' `` Could 've Been You '' `` When Lovers Become Strangers ''
`` Oh No Not My Baby '' `` Whenever You 're Near '' `` Many Rivers to Cross '' `` Walking in Memphis '' `` One by One '' `` Not Enough Love in the World '' ``
The Sun Ai n't Gonna Shine Anymore '' `` Paradise Is Here '' `` Believe '' `` Strong Enough '' `` All or Nothing '' `` Dov'è l'amore '' 2000s `` The Music 's No
Good Without You '' `` Song for the Lonely '' `` Alive Again '' `` A Different Kind of Love Song '' `` When the Money 's Gone '' `` Love One Another '' 2010s ``
You Have n't Seen the Last of Me '' `` Woman 's World '' `` I Hope You Find It '' `` Take It Like a Man '' `` I Walk Alone '' Guest singles
</item 9>

<item 10>
Total Eclipse of the Heart
`` Need Your Love So Bad '' `` It 's Over '' Simply Believe `` Si demain . ( Turn Around ) '' `` Si tout s'arrête ( It 's a Heartache ) `` Darlin ' '' Wings ``
Louise '' Rocks and Honey `` This Is Gonna Hurt '' `` Believe in Me '' `` What You Need from Me '' `` Love Is the Knife '' `` Mom '' Collaborations `` A Rockin
' Good Way ( to Mess Around and Fall in Love ) '' `` Islands '' `` Vergiß Es ( Forget It ) '' `` Amour Éternel ( Eternal Flame ) '' `` Love 's Holding On ''
Other songs `` Sayonara Tokyo '' `` Here She Comes '' `` The Desert Is in Your Heart '' `` I Do n't Know How to Love Him '' Westlife Nicky Byrne Kian Egan Mark
Feehily Shane Filan Brian McFadden Albums Studio albums Westlife Coast to Coast World of Our Own Turnaround Allow Us to Be Frank Face to Face The Love Album
Back Home Where We Are Gravity Compilations Unbreakable : The Greatest Hits Volume 1 Greatest Hits Videos Video albums The Karaoke Collection Concert DVD Where
We Are Tour : Live from the O2 Concert tours Where Dreams Come True Tour World of Our Own Tour Unbreakable Tour Turnaround Tour No.
</item 10>

<item 11>
The Rolling Stones
Miss You '' / `` Far Away Eyes '' `` Beast of Burden '' / `` When the Whip Comes Down '' `` Respectable '' / `` When the Whip Comes Down '' `` Shattered '' ``
Emotional Rescue '' `` She 's So Cold '' / `` Send It to Me '' `` Start Me Up '' `` Waiting on a Friend '' / `` Little T&A '' `` Hang Fire '' / `` Neighbours ''
`` Going to a Go - Go '' ( live ) / `` Beast of Burden '' ( live ) `` Time Is on My Side '' ( live ) / `` Twenty Flight Rock '' ( live ) `` Undercover of the
Night '' `` She Was Hot '' `` Too Much Blood '' `` Harlem Shuffle '' `` One Hit ( To the Body ) '' `` Mixed Emotions '' `` Rock and a Hard Place '' `` Almost
Hear You Sigh '' `` Highwire '' / `` 2000 Light Years from Home '' ( live ) `` Ruby Tuesday '' ( live ) / `` Play with Fire '' ( live ) `` Jumpin ' Jack Flash
'' ( live ) / `` Tumbling Dice '' ( live ) Virgin singles `` Love Is Strong '' `` You Got Me Rocking '' `` Out of Tears '' `` I Go Wild '' `` Like a
</item 11>

<item 12>
Total Eclipse of the Heart
A solo version of the recording was released on her studio album Wings in the following year . BabyPinkStar recorded the song with Tyler in a punk / electronic
remix version that was released as a single in the UK in January 2007 . In 2009 , Tyler released another version of the song with Welsh choral group Only Men
Aloud ! In 2011 , Tyler re-recorded the song on an EP named after the song , released by Cleopatra Records . Her most recent recording of the song appears as a
bonus track on her album Rocks and Honey ( 2013 ) . Charts and certifications ( edit ) Weekly charts ( edit ) Chart ( 1983 ) Peak position Australia ( Kent
Music Report ) Belgium ( Ultratop 50 Flanders ) 14 Canada ( RPM 50 Singles ) Canada ( RPM Adult Contemporary ) 9 France ( IFOP ) Germany ( Official German
Charts ) 16 Ireland ( IRMA ) Italy ( FIMI ) 14 Netherlands ( Dutch Top 40 ) 24 Netherlands ( Single Top 100 ) 18 New Zealand ( Recorded Music NZ ) Norway ( VG -
lista ) South Africa ( Springbok Radio ) Spain ( AFYVE )
</item 12>

<item 13>
The Rolling Stones
`` Lady Jane '' `` Have You Seen Your Mother , Baby , Standing in the Shadow ? '' `` Let 's Spend the Night Together '' / `` Ruby Tuesday '' `` We Love You '' /
`` Dandelion '' `` In Another Land '' `` She 's a Rainbow '' / `` 2000 Light Years from Home '' `` Jumpin ' Jack Flash '' `` Street Fighting Man '' / `` No
Expectations '' `` Honky Tonk Women '' / `` You Ca n't Always Get What You Want '' Rolling Stones / Atlantic singles `` Brown Sugar '' / `` Bitch '' / `` Let It
Rock '' `` Wild Horses '' / `` Sway '' `` Tumbling Dice '' / `` Sweet Black Angel '' `` Happy '' / `` All Down the Line '' `` Angie '' / `` Silver Train '' ``
Doo Doo Doo Doo Doo ( Heartbreaker ) '' / `` Dancing with Mr. D '' `` It 's Only Rock ' n Roll ( But I Like It ) '' `` Ai n't Too Proud to Beg '' / `` Dance
Little Sister '' `` Fool to Cry '' `` Hot Stuff '' Rolling Stones `` Miss You '' / `` Far Away Eyes '' `` Beast of Burden '' / `` When the Whip
</item 13>

<item 14>
Rip It Up (Orange Juice song)
Rip It Up ( Orange Juice song ) - wikipedia Rip It Up ( Orange Juice song ) Jump to : navigation , search `` Rip It Up '' Single by Orange Juice from the album
Rip It Up B - side `` Snake Charmer '' `` A Sad Lament '' Released February 1983 Format 7 '' 12 '' Recorded Berwick Street Studios , London Genre Post-punk
Label Polydor Songwriter ( s ) Edwyn Collins Producer ( s ) Martin Hayles Orange Juice singles chronology `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' (
1983 ) `` Flesh of My Flesh '' ( 1983 ) `` I Ca n't Help Myself '' ( 1982 ) `` Rip It Up '' ( 1983 ) `` Flesh of My Flesh '' ( 1983 ) `` Rip It Up '' was a 1983
single by Scottish post-punk band Orange Juice . It was the second single to be released from their 1982 album of the same name . The song became the band 's
only UK top 40 success , reaching no . 8 in the chart .
</item 14>

<item 15>
Rip It Up (Orange Juice song)
Official Charts Company . Retrieved 26 May 2013 . External links ( edit ) Music video on YouTube ( hide ) Orange Juice Edwyn Collins James Kirk David McClymont
Steven Daly Malcolm Ross Zeke Manyika Studio albums You Ca n't Hide Your Love Forever Rip It Up Texas Fever The Orange Juice Singles `` Falling and Laughing ''
`` Rip It Up '' Compilations Ostrich Churchyard The Heather 's on Fire The Glasgow School Retrieved from ``
https://en.wikipedia.org/w/index.php?title=Rip_It_Up_(Orange_Juice_song)&oldid=751734896 '' Categories : 1983 singles Orange Juice ( band ) songs 1983 songs
Polydor Records singles Songs written by Edwyn Collins Hidden categories : Use dmy dates from May 2015 Use British English from May 2015 All articles with
unsourced statements Articles with unsourced statements from August 2013 Track listings with deprecated parameters Talk Contents About Wikipedia Add links This
page was last edited on 27 November 2016 , at 15 : 08 . About Wikipedia
</item 15>

<item 16>
Total Eclipse of the Heart
Video performances have also been released on Tyler 's DVDs , Bonnie on Tour ( 2006 ) and the DVD edition of Live in Germany 1993 . Credits and personnel ( edit
) Credits adapted from AllMusic ( from the album , Faster Than the Speed of Night ) : Bonnie Tyler -- lead vocals Rick Derringer -- guitar Steve Buslowe -- bass
guitar Roy Bittan -- piano Larry Fast -- synthesizers Steve Margoshes -- additional synths Max Weinberg -- drums Jimmy Maelen -- percussion Holly Sherwood --
lead backing vocals Rory Dodd -- `` Turn around '' and backing vocals Eric Troyer -- backing vocals Other versions by Bonnie Tyler ( edit ) Since the original
release in 1983 , Tyler has re-recorded the song several times for albums and subsequent single releases . Her first and most successful re-recording of the
song was released in 2003 . Tyler recorded a French / English duet version called `` Si demain ... ( Turn Around ) '' with Kareen Antonn . It peaked at number
one in France and Belgium . Tyler released another version of the song in 2004 as a duet with Peter Brocklehurst on his album For You .
</item 16>

<item 17>
Rip It Up (Orange Juice song)
Discogs . Retrieved 26 May 2013 . ^ Jump up to : `` Orange Juice - Rip It Up ( Song ) '' . charts.org.nz . Retrieved 26 May 2013 . Jump up ^ `` Orange Juice -
Rip It Up '' . Discogs . Retrieved 26 May 2013 . Jump up ^ `` Orange Juice '' . Official Charts Company . Retrieved 26 May 2013 .
</item 17>

<item 18>
The Rolling Stones
Numbers from various concerts and rehearsals ( mostly acoustic ) made up Stripped ( UK 9 ; US 9 ) , which featured a cover of Bob Dylan 's `` Like a Rolling
Stone '' , as well as infrequently played songs like `` Shine a Light '' , `` Sweet Virginia '' and `` The Spider and the Fly '' . On 8 September 1994 , the
Stones performed their new song `` Love Is Strong '' as well as `` Start Me Up '' at the 1994 MTV Video Music Awards at Radio City Music Hall in New York . The
band received the Lifetime Achievement Award at the ceremony . The Rolling Stones were the first major recording artists to broadcast a concert over the
Internet ; a 20 - minute video was broadcast on 18 November 1994 using the Mbone at 10 frames per second . The broadcast , engineered by Thinking Pictures and
financed by Sun Microsystems , was one of the first demonstrations of streaming video ; while it was not a true webcast , it introduced many to the technology .
The Rolling Stones ended the 1990s with the album Bridges to Babylon ( UK 6 ; US 3 ) , released in 1997 to mixed reviews .
</item 18>

<item 19>
Rip It Up (Orange Juice song)
The video then cuts back to the control room , this time with the band playing their instruments superimposed over it , before returning to more scenes of a
British city in torrential rain as the band walk around in scuba diving gear . The video finally cuts back to the band playing in a silver foil covered room ,
before superimposing them over a pile of random photographs . UK single release ( edit ) `` Rip It Up '' was released as a single in the UK in February 1983 .
The seven inch vinyl version of the single was available in three versions , a double pack including a second seven - inch and a fold out poster , along with
two versions of the standard release , initially with a silver injection moulded labels , and then subsequently with paper printed labels . The song was also
released on twelve inch vinyl , with extended versions of the title track and B - side . All versions were housed in a paper sleeve depicting a US P - 40
Warhawk fighter plane ( decorated with eyes and teeth ) partially submerged , tail first , in the sea , drawn by Edwyn Collins . Track listing ( edit ) Single 7
'' No .
</item 19>

<item 20>
There's a Guy Works Down the Chip Shop Swears He's Elvis
Retrieved 2014 - 10 - 30 . Jump up ^ Information at Svensk mediedatabas External links ( edit ) freeworld - Kirsty MacColl fansite Kirsty MacColl Studio albums
Desperate Character Kirsty MacColl Kite Electric Landlady Titanic Days Tropical Brainstorm Compilations Galore Notable singles `` They Do n't Know '' `` Keep
Your Hands Off My Baby '' `` There 's a Guy Works Down the Chip Shop Swears He 's Elvis '' `` You Still Believe in Me '' `` Terry '' `` A New England '' `` Days
'' `` Do n't Come The Cowboy With Me Sonny Jim ! ''
</item 20>
=== END ITEM id=b0cb30d989cd7b95 ===

=== ITEM id=e2ec6302ed22b667 ===
Gold sentences and facts:
Sentence 0: On Earth , Ivan 's Ecto - Morphicons are completely unearthed , and he unleashes them on Angel Grove , ordering the parents to commit suicide at the construction site . Fred , Bulk , Skull and the other kids head to the construction site to save their parents . The Rangers return with their new animal - themed Ninja Zords and destroy one of Ivan 's Ecto - Morphicons . Ivan takes control of the other and battles the Rangers himself . The Rangers lead Ivan into space right into the path of Ryan 's Comet , which destroys him . His destruction breaks the hypnosis and the parents are reunited with their children . The Rangers then use the Great Power to restore the Command Center and resurrect Zordon .
  Fact 0.0: On Earth, Ivan's Ecto-Morphicons are completely unearthed.
  Fact 0.1: Ivan unleashes the Ecto-Morphicons on Angel Grove.
  Fact 0.2: Ivan orders the parents to commit suicide at the construction site.
  Fact 0.3: Fred, Bulk, Skull and the other kids head to the construction site to save their parents.
  Fact 0.4: The Rangers return with their new animal-themed Ninja Zords.
  Fact 0.5: The Rangers destroy one of Ivan's Ecto-Morphicons.
  Fact 0.6: Ivan takes control of the other Ecto-Morphicon.
  Fact 0.7: Ivan battles the Rangers himself.
  Fact 0.8: The Rangers lead Ivan into space, right into the path of Ryan's Comet.
  Fact 0.9: Ryan's Comet destroys Ivan.
  Fact 0.10: Ivan's destruction breaks the hypnosis.
  Fact 0.11: The parents are reunited with their children.
  Fact 0.12: The Rangers use the Great Power to restore the Command Center.
  Fact 0.13: The Rangers use the Great Power to resurrect Zordon.

Retrieved items:
<item 1>
Mighty Morphin Power Rangers: The Movie
Force ( 2002 ) Ninja Storm ( 2003 ) Dino Thunder ( 2004 ) S.P.D.
</item 1>

<item 2>
Mighty Morphin Power Rangers: The Movie
For the 2017 film , see Power Rangers ( film ) . Mighty Morphin Power Rangers : The Movie Theatrical release poster Directed by Bryan Spicer Produced by Haim
Saban Shuki Levy Suzanne Todd Screenplay by Arne Olsen Story by John Kamps Arne Olsen Starring Karan Ashley Johnny Yong Bosch Steve Cardenas Jason David Frank
Amy Jo Johnson David Yost Jason Narvy Paul Schrier Paul Freeman Music by Graeme Revell Cinematography Paul Murphy Edited by Wayne Wahrman Production company
Saban Entertainment Toei Company Distributed by 20th Century Fox Release date June 30 , 1995 ( 1995 - 06 - 30 ) Running time 95 minutes Country United States
Language English Budget $15 million Box office $66.4 million Mighty Morphin Power Rangers : The Movie ( also known as Power Rangers : The Movie ) is a 1995
American superhero film based on the television series Mighty Morphin Power Rangers . It stars the ensemble cast of Karan Ashley , Johnny Yong Bosch , Steve
Cardenas , Jason David Frank , Amy Jo Johnson , and David Yost alongside the villains cast from the original series and Paul Freeman as Ivan Ooze .
</item 2>

<item 3>
Mighty Morphin Power Rangers: The Movie
( 2005 ) Episodes Mystic Force ( 2006 ) Episodes Operation Overdrive ( 2007 ) Episodes Jungle Fury ( 2008 ) Episodes RPM ( 2009 ) Episodes Saban Brands Samurai
& Super Samurai ( 2011 -- 2012 ) Season 1 Megaforce & Super Megaforce ( 2013 -- 2014 ) Season 1 Dino Charge & Dino Super Charge ( 2015 -- 2016 ) Season 1 Ninja
Steel & Super Ninja Steel ( 2017 -- 2018 ) Season 1 Beast Morphers ( 2019 ) Films Mighty Morphin Power Rangers : The Movie ( 1995 ) Turbo : A Power Rangers
Movie ( 1997 ) Saban 's Power Rangers ( 2017 ) Web series Power Rangers Hyperforce ( 2017 -- 2018 ) Video games Mighty Morphin Power Rangers ( 1994 ) The Movie
( 1995 ) The Fighting Edition ( 1995 ) Zeo : Battle Racers ( 1996 ) Lightspeed Rescue ( 2000 ) Time Force ( 2001 ) Wild Force ( 2002 ) Ninja Storm ( 2003 ) Dino
Thunder ( 2004
</item 3>

<item 4>
The Divergent Series
. Retrieved 27 May 2014 . Jump up ^ `` Todd Lieberman Offers Updates on ALLEGIANT and Disney 's BEAUTY AND THE BEAST '' . Collider . Retrieved March 27 , 2015 .
Jump up ^ `` How to Audition for a Role on ' The Divergent : Allegiant Part 1 ′ '' . Retrieved March 27 , 2015 . Jump up ^ Zakarin , Jordan ( 11 April 2014 ) .
`` ' Divergent ' Finale ' Allegiant ' Will Be Split Into Two Movies '' . thewrap.com . Retrieved 11 April 2014 . Jump up ^ McNary , Dave ( December 17 , 2015 )
. `` ' Power Rangers , ' Final ' Divergent ' Movie 's Release Dates Moved Back '' . Variety . Retrieved December 19 , 2015 . ^ Jump up to : `` ' Divergent '
Finale to Skip Theaters , Launch as a TV Movie and Spinoff Series ( EXCLUSIVE ) '' . Variety . July 20 , 2016 .
</item 4>

<item 5>
Mighty Morphin Power Rangers: The Movie
The New York Times . Retrieved 2010 - 08 - 07 . Jump up ^ `` Mighty Morphin Power Rangers : The Movie '' . RogerEbert.com . June 30 , 1995 . Retrieved 2010 - 08
- 07 . Jump up ^ Lasalle , Mick ( 1995 - 06 - 30 ) . `` Mighty Mindless ' Rangers ' '' . San Francisco Chronicle . Retrieved 2010 - 08 - 25 . External links (
edit ) Mighty Morphin Power Rangers : The Movie on IMDb Power Rangers Media TV series Saban Entertainment Mighty Morphin Power Rangers ( 1993 -- 1995 ; 2010 )
Season 1 2010 re-version Alien Rangers ( 1996 ) Zeo ( 1996 ) Episodes Turbo ( 1997 ) Episodes in Space ( 1998 ) Episodes Lost Galaxy ( 1999 ) Episodes
Lightspeed Rescue ( 2000 ) Episodes Time Force ( 2001 ) Episodes Disney Wild Force ( 2002 ) Episodes Ninja Storm ( 2003 ) Episodes Dino Thunder ( 2004 )
Episodes S.P.D. (
</item 5>

<item 6>
Mighty Morphin Power Rangers: The Movie
P.D. ( 2005 ) Super Legends ( 2007 ) Legacy Wars ( 2017 ) Others `` Day of the Dumpster '' ( series premiere ) `` Go Go Power Rangers '' ( theme song ) `` Power
Rangers '' ( song ) A Rock Adventure World Tour Live on Stage Collectible Card Game Comics Mighty Morphin Justice League / Power Rangers Home video Mighty
Morphin Universe Rangers Planets Races Villains Zords Related articles Cast members Power / Rangers Super Sentai Power Rangers ( South Korea ) Power Rangers
Dino Force Brave Corporate Haim Saban Saban Entertainment Saban Brands Shuki Levy Tony Oliver Disney Bandai Namco Entertainment Bandai Hasbro Related Saban
series VR Troopers Masked Rider Beetleborgs ( Big Bad & Metallix ) Ninja Turtles : The Next Mutation Mystic Knights of Tir Na Nog Related DIC series Superhuman
Samurai Syber - Squad Tattooed Teenage Alien Fighters from Beverly Hills Related Adness series Kamen Rider : Dragon Knight Films directed by Bryan Spicer Mighty
Morphin Power Rangers : The Movie ( 1995 ) McHale 's Navy ( 1997 ) For Richer or Poorer ( 1997 ) Retrieved from `` https://en.
</item 6>

<item 7>
Mighty Morphin Power Rangers: The Movie
wikipedia.org/w/index.php?title=Mighty_Morphin_Power_Rangers:_The_Movie&oldid=836236492 '' Categories : 1995 films English - language films 1990s action films
1990s martial arts films 1990s science fiction films 1990s superhero films 20th Century Fox films American films American fantasy adventure films American
children 's adventure films American children 's fantasy films American science fiction action films American superhero films Comets in fiction Directorial
debut films Films based on television series Films scored by Graeme Revell Films set in California Films shot in Queensland Films shot in Sydney Martial arts
science fiction films Mighty Morphin Power Rangers Ninja films Power Rangers films Saban Entertainment films Teen superhero films Mecha films Hidden categories
: Film articles using image size parameter Articles needing additional references from May 2015 All articles needing additional references Talk Contents About
Wikipedia Wikiquote Deutsch Ελληνικά Español Français 한국어 Italiano Bahasa Melayu Nederlands 日本 語 Polski Português Română Русский Suomi Svenska ไทย 7 more Edit
links This page
</item 7>

<item 8>
Mighty Morphin Power Rangers: The Movie
Lord Zedd , Rita Repulsa , Goldar , and Mordant arrive at the construction site and crack open the egg , releasing Ivan Ooze after 6,000 years , a morphological
being who ruled Earth with an iron fist before he was overthrown by Zordon and a group of young warriors . Ivan lays siege to the Rangers ' Command Center and
incapacitates Zordon , robbing the Rangers of their powers . As the Rangers return to the Command Center , they find it destroyed and Zordon dying . Zordon 's
assistant Alpha 5 sends the Rangers to the distant planet Phaedos to obtain the Great Power and save Zordon . On the Moon , Ivan usurps Rita and Zedd , trapping
them in a snow globe , then sends his Tengu warriors to Phaedos and begins building an army . He uses children to bring his ooze to their parents , and it
hypnotizes them into becoming his workforce to dig up his Ecto - Morphicon Titans , twin war machines built during his reign .
</item 8>

<item 9>
Mighty Morphin Power Rangers: The Movie
Unsourced material may be challenged and removed . ( May 2015 ) ( Learn how and when to remove this template message ) Four different video game titles based on
the film were released for the Super NES , Sega Genesis , Game Boy , and Game Gear . Marvel Comics released a comic book adaptation and a photo comic book
adaptation of the film in September 1995 . The comic book was printed with two different covers : one featuring fully morphed Rangers and the other featuring
them in their Ninjetti uniforms . Release ( edit ) In its opening weekend , the film earned $13,104,788 , coming in fourth behind Apollo 13 and holdovers
Pocahontas and Batman Forever . It ultimately grossed $66,433,194 against a $15 million budget , making it a financial success . Critical reception ( edit ) The
film holds a 41 % `` Rotten '' rating based on 34 reviews on the review aggregator website Rotten Tomatoes , though there is no summarized consensus given for
it .
</item 9>

<item 10>
Mighty Morphin Power Rangers: The Movie
Jump up ^ Dutka , Elaine ( 1995 - 07 - 06 ) . `` The Sky 's the Limit at Box Office Movies : A total of about $154 million in receipts sets a five - day record
. ` Apollo 13 ' is atop the field with $38.5 million '' . The Los Angeles Times . Retrieved 2010 - 10 - 30 . Jump up ^ `` Mighty Morphin Power Rangers : The
Movie ( 1995 ) '' . Rotten Tomatoes . Retrieved 2015 - 12 - 21 . Jump up ^ Thomas , Kevin ( 1995 - 06 - 30 ) . `` A Dazzling Leap From TV to Big Screen for '
Rangers ' '' . Los Angeles Times . Retrieved 2010 - 08 - 22 . Jump up ^ James , Caryn ( 1995 - 06 - 30 ) . `` FILM REVIEW ; For Power Rangers , Bikinis Are Not
The Issue '' . The New York Times . Retrieved 2010 - 08 - 07 .
</item 10>

<item 11>
Mighty Morphin Power Rangers: The Movie
When Fred Kelman , a friend of the Rangers ' , discovers his father missing , he finds him working at the construction site and discovers Ivan 's plans . On
Phaedos , the Rangers are almost killed by the Tengu , but are rescued by Dulcea , Phaedos ' Master Warrior . She initially tells them to leave for their own
safety , but after hearing of Zordon 's plight , she agrees to help them and takes them to an ancient ruined temple where the Rangers will have to overcome
obstacles to acquire the power of the Ninjetti . Dulcea awakens each Rangers ' animal spirit : Aisha is the bear , Rocky is the ape , Billy is the wolf ,
Kimberly is the crane , Adam is the frog and Tommy is the falcon . The Rangers make their way to the Monolith housing the Great Power , defeating its guardians
, and retrieve the Great Power . On Earth , Ivan 's Ecto - Morphicons are completely unearthed , and he unleashes them on Angel Grove , ordering the parents to
commit suicide at the construction site . Fred , Bulk , Skull and the other kids head to the construction site to save their parents .
</item 11>

<item 12>
Mighty Morphin Power Rangers: The Movie
Русский Suomi Svenska ไทย 7 more Edit links This page was last edited on 13 April 2018 , at 14 : 29 . Text is available under the Creative Commons Attribution -
ShareAlike License ; additional terms may apply . By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark
of the Wikimedia Foundation , Inc. , a non-profit organization . About Wikipedia
</item 12>

<item 13>
Mighty Morphin Power Rangers: The Movie
Mighty Morphin Power Rangers : the Movie - wikipedia Mighty Morphin Power Rangers : the Movie Jump to : navigation , search `` Power Rangers : The Movie ''
redirects here . For the 2015 fan film , see Power / Rangers . For the 2017 film , see Power Rangers ( film ) .
</item 13>

<item 14>
Mighty Morphin Power Rangers: The Movie
The film was then released separately on a single - sided DVD in 2003 . / Blu - ray The film was re-released with different packaging on DVD in 2011 . The film
was then re-released in 2017 in a bundled set with Turbo : A Power Rangers Movie ( this time as two single - sided DVD discs ) to coincide with the reboot film
Power Rangers . References ( edit ) Jump up ^ `` MIGHTY MORPHIN POWER RANGERS ( PG ) ( ! ) '' . British Board of Film Classification . 1995 - 07 - 11 .
Retrieved 2013 - 03 - 19 . ^ Jump up to : Mighty Morphin Power Rangers : The Movie at Box Office Mojo Jump up ^ Gritten , David ( 1995 - 06 - 28 ) . `` Oberon
to Ooze -- It 's All in a Day 's Work '' . The Los Angeles Times . Retrieved 2010 - 08 - 22 . Jump up ^ Dutka , Elaine ( 1995 - 07 - 06 ) .
</item 14>

<item 15>
Mighty Morphin Power Rangers: The Movie
He felt that the characters , with the exception of Ivan Ooze , lacked personalities , and that the scenes of monsters rampaging through the city hearkened back
to the worst Japanese monster films . Mick LaSalle of the San Francisco Chronicle found the fights `` only adequately choreographed , '' called the battle in
the climax `` a complete disaster '' and stating that it made no sense in timing , that protagonists were not very intelligent , and the actors playing them
unremarkable . Home media ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable sources . Unsourced
material may be challenged and removed . ( May 2015 ) ( Learn how and when to remove this template message ) The film was released on VHS and LaserDisc in late
1995 and then as a double feature with 1997 's Turbo : A Power Rangers Movie on a double - sided DVD in 2001 by 20th Century Fox Home Entertainment . Bonus
features included a theatrical trailer and a `` Making Of '' featurette . The film was then released separately on a single - sided DVD in 2003 .
</item 15>

<item 16>
List of Dragon Ball Z episodes
2003 232 -- 253 ( 217 -- 238 edited ) Fusion 15 000000002003 - 09 - 16 - 0000 September 16 , 2003 254 -- 275 ( 239 -- 260 edited ) Kid Buu 16 000000002003 - 11
- 11 - 0000 November 11 , 2003 276 -- 291 ( 261 -- 276 edited ) Individual DVD list ( edit ) Note : The VHS version of `` Z Warriors Prepare '' ( Episodes 109 -
110 ) was released in the US as part of a Burger King Kid 's Meal promotion and never released as a Region 1 DVD . Funimation re-released `` Prelude to Terror
'' with the missing episodes , resulting in 3 - episode and 5 - episode versions of the disc being available . Madman Entertainment in Australia released `` Z
Warriors Prepare '' as a Region 4 DVD on December 12 , 2000 . Name Disc # Release Date Episodes Saga Arrival 000000001999 - 04 - 13 - 0000 April 13 ,
</item 16>

<item 17>
Mighty Morphin Power Rangers: The Movie
Fred , Bulk , Skull and the other kids head to the construction site to save their parents . The Rangers return with their new animal - themed Ninja Zords and
destroy one of Ivan 's Ecto - Morphicons . Ivan takes control of the other and battles the Rangers himself . The Rangers lead Ivan into space right into the
path of Ryan 's Comet , which destroys him . His destruction breaks the hypnosis and the parents are reunited with their children . The Rangers then use the
Great Power to restore the Command Center and resurrect Zordon . In a mid-credits scene , Goldar briefly lounges in Zedd 's throne being served by Mordant only
to panic when Zedd and Rita appear having been released after Ivan was destroyed . Cast ( edit ) Karan Ashley as Aisha Campbell , The Yellow Ranger Johnny Yong
Bosch as Adam Park , The Black Ranger Steve Cardenas as Rocky DeSantos , The Red Ranger Jason David Frank as Tommy Oliver , The White Ranger Amy Jo Johnson as
Kimberly Hart , The Pink Ranger David Yost as Billy Cranston ,
</item 17>

<item 18>
Mighty Morphin Power Rangers: The Movie
Much like the television season that followed the release , it used concepts from the Japanese Super Sentai series Kyoryu Sentai Zyuranger , Ninja Sentai
Kakuranger . It is the first Power Rangers production from Saban Entertainment not to feature any archived footage from Super Sentai . Filming took place in and
around Sydney and Queensland , Australia . It was released by 20th Century Fox on June 30 , 1995 . The film grossed $66.43 million worldwide , but received
middling and polarizing reviews from critics . Contents ( hide ) 1 Plot 2 Cast 2.1 Voices 3 Music 4 Adaptations in other media 5 Release 5.1 Critical reception
6 Home media 7 References 8 External links Plot ( edit ) The Power Rangers participate with Bulk and Skull in a charity skydive for the Angel Grove observatory
, in anticipation of Ryan 's Comet which is scheduled to pass by in two days . Bulk and Skull miss the target landing zone and accidentally land on a
construction site where a giant egg has been unearthed .
</item 18>

<item 19>
Mighty Morphin Power Rangers: The Movie
The Pink Ranger David Yost as Billy Cranston , The Blue Ranger Paul Schrier as Farkas `` Bulk '' Bulkmeier Jason Narvy as Eugene `` Skull '' Skullovitch Paul
Freeman as Ivan Ooze Gabrielle Fitzpatrick as Dulcea Nicholas Bell as Zordon Peta - Maree Rixon as Alpha 5 Jean Paul Bell as Mordant Kerry Casey as Goldar Mark
Ginther as Lord Zedd Julia Cortez as Rita Repulsa Jamie Croft as Fred Kelman Paul Goddard and Robert Simper as Construction workers Voices ( edit ) Kerrigan
Mahan as Goldar Robert L. Manahan as Zordon Robert Axelrod as Lord Zedd Barbara Goodson as Rita Repulsa Richard Wood as Alpha 5 Martin G. Metcalf as Mordant
Music ( edit ) See also : Mighty Morphin Power Rangers The Movie : Original Soundtrack Album and Mighty Morphin Power Rangers The Movie : Original Motion
Picture Score Adaptations in other media ( edit ) This section does not cite any sources . Please help improve this section by adding citations to reliable
sources . Unsourced material may be challenged and removed .
</item 19>

<item 20>
Mighty Morphin Power Rangers: The Movie
Kevin Thomas of the Los Angeles Times thought it was characterized by `` a barrage of spectacular special effects , a slew of fantastic monsters , a ferociously
funny villain -- and , most important , a refreshing lack of pretentiousness . '' Thomas lauded director Bryan Spicer for raising the quality of production
values for a feature film adaptation of the TV series while maintaining a likable `` comic - book look and sense of wonder '' and wholesome high school
characters parents would approve of . Caryn James of The New York Times thought that story-wise , it resembles multiple episodes of the television series
stringed together with slightly better special effects , and that the result was loud , headache - inducing and boring for adults but that children would enjoy
it . James further stated that too much of its running time is spent showing the Rangers without their powers . Roger Ebert gave it only half a star out of a
possible four stars , saying that it is `` as close as you can get to absolute nothing and still have a product to project on the screen , '' comparing it to
synthetic foods in brightly marketed packaging with no nutritional content .
</item 20>
=== END ITEM id=e2ec6302ed22b667 ===

=== ITEM id=0a290850a369e9cb ===
Gold sentences and facts:
Sentence 0: Paola Suárez (born 23 June 1976) is a retired professional tennis player from Argentina.
  Fact 0.0: Paola Suárez was born on 23 June 1976.
  Fact 0.1: Paola Suárez is a retired professional tennis player.
  Fact 0.2: Paola Suárez is from Argentina.
Sentence 1:  She was one of the most prominent women's doubles players throughout the early and mid-2000s, winning eight Grand Slam titles, all of them with Virginia Ruano Pascual, and holding the No. 1 doubles ranking for 87 non-consecutive weeks.
  Fact 1.0: Paola Suárez was one of the most prominent women's doubles players throughout the early and mid-2000s.
  Fact 1.1: Paola Suárez won eight Grand Slam titles.
  Fact 1.2: All eight of Paola Suárez's Grand Slam titles were won with Virginia Ruano Pascual.
  Fact 1.3: Paola Suárez held the No. 1 doubles ranking for 87 non-consecutive weeks.
Sentence 2:  He reached a career high singles ranking of 274 in July 2011, but is much better known as a leading doubles player with a huge serve.
  Fact 2.0: Paola Suárez reached a career high singles ranking of 274 in July 2011.
  Fact 2.1: Paola Suárez is much better known as a leading doubles player with a huge serve.

Retrieved items:
<item 1>
1999 Copa Colsanitas – Singles
The 1999 Copa Colsanitas – Singles was the singles event of the second edition of the Copa Colsanitas; a WTA Tier IV tournament and the most prestigious women's
tennis tournament held in Colombia and Hispanic America.

 Paola Suárez was the defending champion but lost in the semifinals to Christína Papadáki.
</item 1>

<item 2>
Francesca Schiavone
Francesca Schiavone (] ; born 23 June 1980 in Milan) is an Italian tennis player who turned professional in 1998.

 She won the 2010 French Open singles title, becoming the first Italian woman to win a Grand Slam event in singles.

 She was also runner-up at the 2011 French Open.

 Her career high ranking is world No. 4, achieved on 31 January 2011.

 To date, Schiavone is the last one handed-backhand player to win a Grand Slam title on the women's tour.
</item 2>

<item 3>
Michael Venus (tennis)
Michael Venus (born 16 October 1987) is a New Zealand professional tennis player.

 He reached a career high singles ranking of 274 in July 2011, but is much better known as a leading doubles player with a huge serve.

 His highest ranking in this discipline is 12, gained in July 2017.

 He won the final of the 2017 French Open partnering with American Ryan Harrison, and followed that with a runner-up finish in the 2017 US Open mixed doubles
with Chan Hao-ching of Chinese Taipei as his partner.
</item 3>

<item 4>
Iveta Benešová
Iveta Benešová (] ) (formerly Melzer, Czech: Melzerová ; born 1 February 1983) is a Czech former professional tennis player.

 She began playing tennis at age of 7 and turned professional in 1998 in Prague.

 She has won two WTA Tour events and one Grand Slam in mixed doubles partnering with Jürgen Melzer at the 2011 Wimbledon Championships.

 On 14 September 2012 she married Jürgen Melzer and adopted his family name.

 She announced her retirement from professional tennis via her Facebook page 13/08/2014.

 In 2015, she divorced Melzer and reverted to using her maiden name.
</item 4>

<item 5>
1999 Egger Tennis Festival – Doubles
The 1999 Egger Tennis Festival – Singles was the singles event of the twenty-ninth edition of the Egger Tennis Festival; a WTA Tier IV tournament and the second
most prestigious women's tennis tournament held in Austria.

 Laura Montalvo and Paola Suárez were the defending champions, but they didn't compete together this year.

 Montalvo played with Olga Lugina as the third seed, while Suárez teamed up with Virginia Ruano Pascual as the second seed.
</item 5>

<item 6>
1999 Copa Colsanitas – Doubles
The 1999 Copa Colsanitas – Doubles was the doubles event of the second edition of the Copa Colsanitas; a WTA Tier IV tournament and the most prestigious women's
tennis tournament held in Colombia and Hispanic America.

 Janette Husárová and Paola Suárez were the defending champions but only Suárez competed that year with Laura Montalvo.
</item 6>

<item 7>
Clarisa Fernández
Clarisa Fernández (born 28 August 1981) is a retired Argentine tennis player who is best known for her semi-final appearance at the 2002 French Open, the first
Argentine since Sabatini in 1992 to reach that stage.

 Fernández was ranked 87th in the world at the time of her shocking result.

 She defeated, in order: (Q) Lubomira Bacheva, Jelena Kostanić, Kim Clijsters, (13) Elena Dementieva, Paola Suárez, before losing to second-seeded Venus
Williams in straight sets.
</item 7>

<item 8>
1994 ATP Buenos Aires – Singles
Àlex Corretja defeated Javier Frana 6–3, 5–7, 7–6 to win the 1994 ATP Buenos Aires singles competition.

 Carlos Costa was the defending champion.
</item 8>

<item 9>
1994 Movistar Open – Singles
Javier Frana was the defending champion but lost in the quarterfinals to Alberto Berasategui.
</item 9>

<item 10>
1993 Movistar Open – Singles
Javier Frana defeated Emilio Sánchez 7–5, 3–6, 6–3 to win the 1993 Movistar Open singles competition.
</item 10>

<item 11>
2014 Suzhou Ladies Open – Doubles
Tímea Babos and Michaëlla Krajicek were the defending champions, having won the event in 2013, however both players chose not to participate.
</item 11>

<item 12>
1996 Abierto Mexicano de Tenis – Doubles
Javier Frana and Leonardo Lavalle were the defending champions but lost in the first round to Luis Lobo and Javier Sánchez.
</item 12>

<item 13>
Paola Suárez
Paola Suárez (born 23 June 1976) is a retired professional tennis player from Argentina.

 She was one of the most prominent women's doubles players throughout the early and mid-2000s, winning eight Grand Slam titles, all of them with Virginia Ruano
Pascual, and holding the No. 1 doubles ranking for 87 non-consecutive weeks.

 She was also a singles semifinalist at the 2004 French Open.
</item 13>

<item 14>
1999 Brasil Open – Doubles
The 1999 Brasil Open – Doubles was the tennis doubles event of the first edition of the most prestigious tournament in Brazil.

 Argentinian team Laura Montalvo and Paola Suárez won the title, in what was the team's second title of the year, defeating Janette Husárová and Florencia Labat
in the final.
</item 14>

<item 15>
Javier Frana
Javier Alberto Frana (born 25 December 1966) is a former tennis player from Argentina and current tennis commentator for ESPN Latin America.
</item 15>

<item 16>
1999 Italian Open – Women's Doubles
The 1999 Italian Open – Doubles was the doubles event of the fifty-fifth edition of the tennis tournament played at Rome, Italy, the most prestigious tennis
tournament in Southern Europe.

 It was the fifth WTA Tier I tournament of the year, and part of the European claycourt season.

 Virginia Ruano Pascual and Paola Suárez were the defending champions, but lost to Martina Hingis and Anna Kournikova in the quarterfinals.
</item 16>

<item 17>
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
</item 17>

<item 18>
Jürgen Melzer
Jürgen Melzer (born 22 May 1981 in Vienna) is an Austrian tennis player.

 He reached a career-high singles ranking of world No. 8 in April 2011, and a doubles ranking of world No. 6 in September 2010.

 He is a left-handed tennis player, but is right-handed in everyday life.

 He has a younger brother, Gerald Melzer, with whom he has played doubles in several tournaments.
</item 18>

<item 19>
1993 ATP Buenos Aires – Doubles
Pablo Albano and Javier Frana were the defending champions, but lost in the quarterfinals this year.
</item 19>

<item 20>
Patricia Tarabini
Patricia Tarabini (born 6 August 1968) is an Argentine former tennis player.

 Tarabini represented her country and won the bronze Olympic medal at the 2004 Athens games, with Paola Suárez, where they lost 7–9 in the third set to eventual
gold medalists from China, Sun Tiantian and Li Ting.

 On May 9, 1988, Patricia reached her highest singles ranking; world number 29.

 Tarabini's highest doubles ranking was world number 12, which she achieved on August 17, 1998.

 Patricia turned pro in 1986, and won a total of 15 top-level doubles titles in her career.

 She is the 1996 French Open mixed doubles champion, which she won with Javier Frana.
</item 20>
=== END ITEM id=0a290850a369e9cb ===

=== ITEM id=e660a0e0dd1c4d05 ===
Gold sentences and facts:
Sentence 0: Top 20 rankings as of 16 October 2017 Rank Change Team Points Germany 1631 Brazil 1619 Portugal 1446 Argentina 1445 5 Belgium 1333 6 Poland 1323 7 France 1226 8 Spain 1218 9 Chile 1173 10 Peru 1160 11 Switzerland 1134 12 England 1116 13 Colombia 1095 14 Wales 1072 15 Italy 1066 16 Mexico 1060 17 Uruguay 1034 18 Croatia 1013 19 7 Denmark 1001 20 9 Netherlands 931 * Change from 14 September 2017 Complete rankings at FIFA.com
  Fact 0.0: The top 20 rankings are as of 16 October 2017.
  Fact 0.1: Germany is ranked 1 with 1631 points.
  Fact 0.2: Brazil is ranked 2 with 1619 points.
  Fact 0.3: Portugal is ranked 3 with 1446 points.
  Fact 0.4: Argentina is ranked 4 with 1445 points.
  Fact 0.5: Belgium is ranked 5 with 1333 points.
  Fact 0.6: Poland is ranked 6 with 1323 points.
  Fact 0.7: France is ranked 7 with 1226 points.
  Fact 0.8: Spain is ranked 8 with 1218 points.
  Fact 0.9: Chile is ranked 9 with 1173 points.
  Fact 0.10: Peru is ranked 10 with 1160 points.
  Fact 0.11: Switzerland is ranked 11 with 1134 points.
  Fact 0.12: England is ranked 12 with 1116 points.
  Fact 0.13: Colombia is ranked 13 with 1095 points.
  Fact 0.14: Wales is ranked 14 with 1072 points.
  Fact 0.15: Italy is ranked 15 with 1066 points.
  Fact 0.16: Mexico is ranked 16 with 1060 points.
  Fact 0.17: Uruguay is ranked 17 with 1034 points.
  Fact 0.18: Croatia is ranked 18 with 1013 points.
  Fact 0.19: Denmark is ranked 19 with 1001 points and has a rank change of 7.
  Fact 0.20: Netherlands is ranked 20 with 931 points and has a rank change of 9.
  Fact 0.21: The rank changes are measured from 14 September 2017.
  Fact 0.22: The complete rankings are available at FIFA.com.

Retrieved items:
<item 1>
FIFA World Rankings
Archived from the original on 25 December 2011 . Retrieved 13 April 2011 . Jump up ^ `` Olympics -- updated draw procedure , with teams '' . CAFOnline.com .
Confederation of African Football . 12 April 2011 . Retrieved 13 April 2011 . ^ Jump up to : `` The world rankings riddle '' . BBC Sport. 21 December 2000 .
Jump up ^ `` FIFA adapting new world rankings '' ( PDF ) . Associated Press . 2 June 2006 . Retrieved 23 July 2017 . Jump up ^ `` FIFA chief praises IFA 's work
'' . The Jerusalem Post . 29 August 2008 . Archived from the original on 27 April 2011 . Retrieved 13 February 2009 . Blatter was also asked about Israel 's
unrealistic FIFA ranking . Despite failing to qualify for a major tournament in 38 years , the national team is currently ranked number 16 in the world , ahead
of such team as Greece , Sweden and Denmark , and just two places below England .
</item 1>

<item 2>
FIFA World Rankings
The change is perceived to respond to criticisms that the FIFA World Rankings , based upon the previous calculation method in use from January 1999 to June 2006
, did not effectively reflect the relative strengths of the national teams . Alternative systems have been devised , such as the World Football Elo Ratings ,
based on the Elo rating system used in chess and Go , ranking teams . In September 2017 , FIFA announced they were reviewing the ranking system and will decide
after the end of the 2018 FIFA World Cup qualification if any changes are to be made to improve the ranking .
</item 2>

<item 3>
FIFA World Rankings
From the following August , this list was more frequently updated , to be published most months . Significant changes were implemented in January 1999 and again
in July 2006 , as a reaction to criticisms of the system . Historical records of the rankings , such as listed at FIFA.com , reflect the method of calculation
in use at the time , as the current method has not been applied retrospectively to rankings prior to July 2006 . Membership of FIFA has expanded from 167 to 209
since the rankings began ; all 209 members are currently included in the rankings . 1993 -- 1998 calculation method ( edit ) The ranking formula used from
August 1993 until December 1998 was very simplistic and quickly became noticed for its lack of supporting factors . When the rankings were initially introduced
, a team received one point for a draw or three for a victory in FIFA - recognised matches -- much the same as a traditional league scoring system . This was a
quite simplistic approach , however , and FIFA quickly realised that there were many factors affecting international matches .
</item 3>

<item 4>
FIFA World Rankings
Jump up ^ `` Soccer : Quirky FIFA rankings system sees Israel climb to # 15 '' . The Jerusalem Post . 13 November 2008 . Archived from the original on 16
November 2008 . Retrieved 13 February 2009 . Israel continued its baffling rise up the FIFA rankings on Wednesday , climbing one more position to a best - ever
15th in the world . Amazingly , the national team , which has n't reached a major tournament since the 1970 World Cup , is ahead of such teams as Greece ( 18 )
, Nigeria ( 22 ) , Sweden ( 29 ) , Scotland ( 33 ) , Denmark ( 34 ) and the Republic of Ireland ( 36 ) Jump up ^ `` The Last Word : It 's time to get rid of the
FIFA rankings '' . The Jerusalem Post . 14 November 2008 . Archived from the original on 16 November 2008 . Retrieved 13 February 2009 .
</item 4>

<item 5>
FIFA World Rankings
In July 2014 , Germany took over the lead once again , having won the 2014 FIFA World Cup . In July 2015 , Argentina reached the top spot for the first time
since 2008 , after reaching both the 2014 FIFA World Cup Final , as well as the 2015 Copa America Final . In November 2015 , Belgium became the leader in the
FIFA rankings for the first time , after topping their Euro 2016 qualifying group . Belgium led the rankings until April 2016 , when Argentina returned to the
top . On April 6 , 2017 , Brazil returned to the No. 1 spot for the first time since just prior to the 2010 World Cup , but Germany regained the top spot in
July after winning the Confederations Cup . Uses of the rankings ( edit ) The rankings are used by FIFA to rank the progression and current ability of the
national football teams of its member nations , and claims that they create `` a reliable measure for comparing national A-teams '' . They are used as part of
the calculation , or the entire grounds to seed competitions .
</item 5>

<item 6>
FIFA World Rankings
FIFA World rankings - wikipedia FIFA World rankings This is the latest accepted revision , reviewed on 25 October 2017 . Jump to : navigation , search This
article is about the men 's rankings . For the women 's rankings , see FIFA Women 's World Rankings . Top 20 rankings as of 16 October 2017 Rank Change Team
Points Germany 1631 Brazil 1619 Portugal 1446 Argentina 1445 5 Belgium 1333 6 Poland 1323 7 France 1226 8 Spain 1218 9 Chile 1173 10 Peru 1160 11 Switzerland
1134 12 England 1116 13 Colombia 1095 14 Wales 1072 15 Italy 1066 16 Mexico 1060 17 Uruguay 1034 18 Croatia 1013 19 7 Denmark 1001 20 9 Netherlands 931 * Change
from 14 September 2017 Complete rankings at FIFA.com The FIFA World Ranking is a ranking system for men 's national teams in association football , currently
led by Germany .
</item 6>

<item 7>
FIFA World Rankings
Travour.com. 1 June 2006 . Archived from the original on 14 June 2006 . Jump up ^ Cummings , Michael . `` FIFA World Rankings Place Brazil 18th , Reinforce
Flawed Nature of System '' . Retrieved 21 May 2013 . Jump up ^ Freitas , Paulo . `` Scolari blames FIFA for Brazil 's poor ranking '' . Retrieved 16 June 2013 .
^ Jump up to : Burnton , Simon ( 17 October 2013 ) . `` With a bit of planning England could have been seeded ahead of the Swiss '' . The Guardian . Retrieved
15 June 2015 . Jump up ^ `` Romania , Wales set to be surprise World Cup top seeds '' . USA Today . Associated Press . 23 July 2015 . Retrieved 29 July 2015 .
Romania took advice from a consultant who decoded some mysteries of a ranking system used by FIFA since 1992 . Jump up ^ Gavril , Victor ( 5 July 2015 ) .
</item 7>

<item 8>
FIFA World Rankings
Retrieved 13 February 2009 . So the news this week that Israel has risen another place to number 15 in the latest FIFA rankings , above Mexico ( 25 ) , Nigeria
( 22 ) , the US ( 24 ) and Colombia ( 40 ) , only serves to underline the futility of the ranking system . Jump up ^ `` FIFA Ranking : November 2008 preview (
II ) '' . Football-Rankings.info. 20 October 2008 . Retrieved 13 February 2009 . Israel will improve ( again ! ) their best ever ranking , climbing one place to
15th . With a win ( instead of a draw ) against Latvia they would have been tied for 8th place with Russia . Jump up ^ Alistair Tweedale ( 13 October 2015 ) .
`` Belgium rise to No1 in Fifa world rankings after they beat Israel -- despite playing one tournament in 13 years '' . The Telegraph . Retrieved 14 November
2015 . Jump up ^ `` FIFA Rankings '' . Travour.com. 1 June 2006 .
</item 8>

<item 9>
FIFA World Rankings
The teams of the member nations of FIFA , football 's world governing body , are ranked based on their game results with the most successful teams being ranked
highest . The rankings were introduced in December 1992 , and eight teams ( Argentina , Belgium , Brazil , France , Germany , Italy , the Netherlands and Spain
) have held the top position , of which Brazil have spent longest ranked first . A points system is used , with points being awarded based on the results of all
FIFA - recognised full international matches . Under the existing system , rankings are based on a team 's performance over the last four years , with more
recent results and more significant matches being more heavily weighted to help reflect the current competitive state of a team . The ranking system was most
recently revamped after the 2006 World Cup , with the first edition of the new series of rankings issued on 12 July 2006 . The most significant change is that
the rankings are now based on results over the previous four years instead of the previous eight years .
</item 9>

<item 10>
FIFA World Rankings
FIFA. 24 August 2011 . Archived from the original on 25 September 2011 . Retrieved 26 August 2011 . Jump up ^ Team of the Year Award 2010 Archived 18 December
2010 at the Wayback Machine . on the FIFA website Jump up ^ Best Mover of the Year Archived 20 July 2008 at the Wayback Machine . on the FIFA website Jump up ^
Spain on top and Wales highest climber on the FIFA website Jump up ^ Top Team and the Best Mover of the Year on the FIFA website ( PDF ) Jump up ^ Spain finish
2012 on top , Colombia in fifth . FIFA.com . Retrieved on 12 August 2013 . Jump up ^ `` Spain on top , Ukraine highest climber '' . fifa.com. 19 December 2013 .
Retrieved 19 December 2013 . Jump up ^ `` Germany conquer 2014 , Belgium , Slovakia impress '' . fifa.com. 18 December 2014 . Retrieved 18 December 2014 . Jump
up ^ `` Belgium and Turkey claim awards , Hungary return '' .
</item 10>
=== END ITEM id=e660a0e0dd1c4d05 ===
