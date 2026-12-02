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

=== ITEM id=f0d16e5b215fd7a6 ===
Gold sentences and facts:
Sentence 0: Pterostyrax, the epaulette tree, is a small genus of four species of deciduous large shrubs or small trees in the family Styracaceae, native to eastern Asia in China and Japan.
  Fact 0.0: Pterostyrax is also called the epaulette tree.
  Fact 0.1: Pterostyrax is a small genus.
  Fact 0.2: Pterostyrax has four species.
  Fact 0.3: Pterostyrax species are deciduous.
  Fact 0.4: Pterostyrax species are large shrubs or small trees.
  Fact 0.5: Pterostyrax is in the family Styracaceae.
  Fact 0.6: Pterostyrax is native to eastern Asia.
  Fact 0.7: Pterostyrax is native to China.
  Fact 0.8: Pterostyrax is native to Japan.
Sentence 1: Dregea is a genus of vines in the Apocynaceae, first described as a genus with this name in 1838.
  Fact 1.0: Dregea is a genus of vines.
  Fact 1.1: Dregea is in the family Apocynaceae.
  Fact 1.2: Dregea was first described as a genus with this name in 1838.
Sentence 2:  It is native to Africa and southern Asia.
  Fact 2.0: Dregea is native to Africa.
  Fact 2.1: Dregea is native to southern Asia.

Retrieved items:
<item 1>
Huernia
The genus Huernia (family Apocynaceae, subfamily Asclepiadoideae) consists of stem succulents from Eastern and Southern Africa, first described as a genus in
1810.

 The flowers are five-lobed, usually somewhat more funnel- or bell-shaped than in the closely related genus "Stapelia", and often striped vividly in contrasting
colours or tones, some glossy, others matt and wrinkled depending on the species concerned.

 To pollinate, the flowers attract flies by emitting a scent similar to that of carrion.

 The genus is considered close to the genera "Stapelia" and "Hoodia".

 The name is in honour of Justin Heurnius (1587–1652) a Dutch missionary who is reputed to have been the first collector of South African Cape plants.

 His name was actually mis-spelt by the collector.
</item 1>

<item 2>
Styrax fraserensis
Styrax fraserensis is a species of flowering plant in the genus "Styrax" and family Styracaceae.

 It is a tree endemic to Peninsular Malaysia.

 It is threatened by habitat loss.
</item 2>

<item 3>
Lithocarpus
Lithocarpus is a genus in the beech family Fagaceae, differing from "Quercus" in the erect spikes of insect-pollinated male flowers and the short styles with
punctate stigmas on the female flowers.

 The World Checklist (see link below) accepts 334 species, though some other texts suggest as few as 100 species.

 About 100 Asian species of the genus were formerly treated in the genus "Pasania".

 All are native to east and southeast Asia.

 These Asian species do not have a well-known English vernacular name, though the generic term stone oak has been proposed.
</item 3>

<item 4>
Rhabdodontidae
Rhabdodontids were herbivorous ornithopod dinosaurs from the Cretaceous Period.

 Rhabdodontids were similar to large, robust "hypsilophodonts", with deep skulls and jaws.

 The family was first proposed by David B. Weishampel and colleagues in 2002.

 The rhabdodontids were defined as "the most recent common ancestor of "Zalmoxes robustus" and "Rhabdodon priscus" and all the descendants of this common
ancestor".

 In 2005, Paul Sereno defined the family as "the most inclusive clade containing "Rhabdodon priscus" but not "Parasaurolophus walkeri"".

 The Rhabdodontidae includes the type genus "Rhabdodon", "Zalmoxes", "Mochlodon" and possibly "Muttaburrasaurus".

 Rhabdodontid fossils have been found in Europe and Australia in formations dating from the Early to Late Cretaceous, 100 to 66 million years ago.

 Ősi "et al."
</item 4>

<item 5>
Strobilanthes
Strobilanthes is a genus of about 350 species of flowering plants in the family Acanthaceae, mostly native to tropical Asia and Madagascar, but with a few
species extending north into temperate regions of Asia.

 Many species are cultivated for their 2-lipped, hooded flowers in shades of blue, pink, white and purple.

 Most are frost-tender and require protection in frost-prone areas.
</item 5>

<item 6>
Ornithodoros savignyi
Ornithodoros savignyi aka Sand tampan or African eyed tampan or Kalahari sand tampan, is one of some 37 species in the genus "Ornithodoros" and is a soft tick
with a leathery, mammillated integument, causing paralysis and tampan toxicosis, two unrelated conditions.

 The sand tampan is an ectoparasite on humans, their livestock and wild animals, including birds and bats.

 Occurring in semi-desert areas of Africa, Saudi Arabia and other parts of the Persian Gulf, India, Sri Lanka and into Asia, it is able to survive for lengthy
periods without feeding, spending most of its life burrowed under sand or loose soil, often in wait for animals that rest or sleep under trees or in the lee of
rocks, but also in places where people or their animals congregate such as marketplaces, places of worship, cattle kraals and village squares.

 The timing of its activity is geared to coincide with that of potential hosts, but hot sunny conditions are usually avoided.
</item 6>

<item 7>
Deutzia
Deutzia ( or ) is a genus of about 60 species of flowering plants in the family Hydrangeaceae, native to eastern and central Asia (from the Himalayas east to
Japan and the Philippines), and Central America and also Europe.

 By far the highest species diversity is in China, where 50 species occur.
</item 7>

<item 8>
Rhabdodontidae
Ősi "et al." (2012) proposed that "Rhabdodon" underwent gigantism on the mainland, as opposed to "Zalmoxes" and "Mochlodon" experiencing nanism on island
habitats.

 In 2013, Darren Naish discovered a tiny rhabdodont tibia from Sebeș, Romania, turning out to be the smallest known; a paper (Brusette et "al" 2013.)

 later in the same year identified it as "Zalmoxes", cf. "Z. shqiperorum".
</item 8>

<item 9>
Hydrangea
Hydrangea ( ; common names hydrangea or hortensia) is a genus of 70–75 species of flowering plants native to southern and eastern Asia (China, Japan, Korea, the
Himalayas, and Indonesia) and the Americas.

 By far the greatest species diversity is in eastern Asia, notably China, Japan, and Korea.

 Most are shrubs 1 to 3 meters tall, but some are small trees, and others lianas reaching up to 30 m by climbing up trees.

 They can be either deciduous or evergreen, though the widely cultivated temperate species are all deciduous.
</item 9>

<item 10>
Dregea sinensis
Dregea sinensis is a species of plant in the Apocynaceae family that is native to China.
</item 10>

<item 11>
Styrax crotonoides
Styrax crotonoides is a species of plant in the genus "Styrax" and family Styracaceae.

 It is found in Peninsular Malaysia and Singapore.
</item 11>

<item 12>
Pterostyrax hispidus
Pterostyrax hispidus, the epaulette tree or fragrant epaulette tree, is a species of flowering plant in the family Styracaceae, native to China and Japan.

 Growing to 15 m tall by 12 m broad, it is a substantial, spreading, deciduous shrub with oval leaves up to 20 cm long, and clusters of pure white, fragrant,
pendent flowers in summer.
</item 12>

<item 13>
Aspidistra
Aspidistra is a genus of flowering plants in the family Asparagaceae, subfamily Nolinoideae, native to eastern and southeastern Asia, particularly China and
Vietnam.

 They grow in shade under trees and shrubs.

 Their leaves arise more or less directly from ground level, where their flowers also appear.

 The number of species known has increased considerably from the 1980s onwards, with around 100 accepted as of July 2013 . "

Aspidistra elatior" is common worldwide as a foliage house plant that is very tolerant of neglect.

 It and other species can also be grown in shade outside, where they are generally hardy to -5 C .
</item 13>

<item 14>
Styrax
Storax or snowbell is the common names of Styrax, a genus of about 130 species of large shrubs or small trees in the family Styracaceae, mostly native to warm
temperate to tropical regions of the Northern Hemisphere, with the majority in eastern and southeastern Asia, but also crossing the equator in South America.

 The resin obtained from the tree is called storax or benzoin (not to be confused with the "Liquidambar" storax balsam).
</item 14>

<item 15>
Pterostyrax
Pterostyrax, the epaulette tree, is a small genus of four species of deciduous large shrubs or small trees in the family Styracaceae, native to eastern Asia in
China and Japan.

 They grow 4 - tall, with alternate, simple ovate leaves 6 - long and 4 - broad.

 The flowers are white, produced in dense panicles 8 - long.

 The fruit is an oblong dry drupe, with longitudinal ribs or narrow wings (the wings are absent in the related genus "Styrax", whence the name "Pterostyrax",
"winged styrax").
</item 15>

<item 16>
Dregea
Dregea is a genus of vines in the Apocynaceae, first described as a genus with this name in 1838.

 It is native to Africa and southern Asia.
</item 16>

<item 17>
Lepidozamia
Lepidozamia is a genus of two species of cycad, both endemic to Australia.

 The name, derived from the Greek word lepidos, meaning scaly, refers to the scale-like structure of the stem and leaf bases.

 They are native to rainforest climates in eastern Queensland and eastern New South Wales.

 They have a chromosome number of 2n = 18.
</item 17>

<item 18>
Styrax vilcabambae
Styrax vilcabambae (syn.

 "Pamphilia vilcabambae" D.R.Simpson) is a species of flowering plant in the genus "Styrax" and the family Styracaceae.

 It is endemic to Peru.
</item 18>

<item 19>
Dregea volubilis
Dregea volubilis is a species of plant in the Apocynaceae family that is native to India.
</item 19>

<item 20>
Styrax litseoides
Styrax litseoides is a species of flowering plant in the genus "Styrax" and family Styracaceae.

 It is endemic to Vietnam.
</item 20>
=== END ITEM id=f0d16e5b215fd7a6 ===

=== ITEM id=fcc19b08aea3a534 ===
Gold sentences and facts:
Sentence 0: `` Ca n't Get You Out of My Head '' is a song recorded by Australian singer Kylie Minogue for her eighth studio album , titled Fever , which she released in 2001 . The song was released in Australia by Parlophone as the lead single from the album on 8 September 2001 . It was released on 17 September 2001 in the United Kingdom . In the United States , the single was released on 18 February 2002 . Jointly written , composed , and produced by Cathy Dennis and Rob Davis , `` Ca n't Get You Out of My Head '' is a midtempo dance - pop song which lyrically details its narrator 's obsession towards her lover . The song is famous for its `` la la la '' hook .
  Fact 0.0: 'Can't Get You Out of My Head' is a song.
  Fact 0.1: 'Can't Get You Out of My Head' is recorded by Australian singer Kylie Minogue.
  Fact 0.2: 'Can't Get You Out of My Head' was recorded for Kylie Minogue's eighth studio album.
  Fact 0.3: The eighth studio album is titled Fever.
  Fact 0.4: Kylie Minogue released Fever in 2001.
  Fact 0.5: 'Can't Get You Out of My Head' was released in Australia by Parlophone.
  Fact 0.6: 'Can't Get You Out of My Head' was released in Australia as the lead single from Fever.
  Fact 0.7: The Australian release of 'Can't Get You Out of My Head' was on 8 September 2001.
  Fact 0.8: 'Can't Get You Out of My Head' was released in the United Kingdom on 17 September 2001.
  Fact 0.9: 'Can't Get You Out of My Head' was released in the United States as a single on 18 February 2002.
  Fact 0.10: 'Can't Get You Out of My Head' was jointly written by Cathy Dennis and Rob Davis.
  Fact 0.11: 'Can't Get You Out of My Head' was jointly composed by Cathy Dennis and Rob Davis.
  Fact 0.12: 'Can't Get You Out of My Head' was jointly produced by Cathy Dennis and Rob Davis.
  Fact 0.13: 'Can't Get You Out of My Head' is a midtempo dance-pop song.
  Fact 0.14: 'Can't Get You Out of My Head' lyrically details its narrator's obsession towards her lover.
  Fact 0.15: The song is famous for its 'la la la' hook.

Retrieved items:
<item 1>
Can't Get You Out of My Head
Single by Kylie Minogue from the album Fever B - side `` Boy '' `` Rendezvous at Sunset '' Released 8 September 2001 ( 2001 - 09 - 08 ) Format CD digital
download Recorded 2001 ; London , England Genre Synthpop dance - pop Length 3 : 50 Label Parlophone Songwriter ( s ) Cathy Dennis Rob Davis Producer ( s ) Cathy
Dennis Rob Davis Kylie Minogue singles chronology `` Your Disco Needs You '' ( 2001 ) `` Ca n't Get You Out of My Head '' ( 2001 ) `` In Your Eyes '' ( 2002 )
`` Your Disco Needs You '' ( 2001 ) `` Ca n't Get You Out of My Head '' ( 2001 ) `` In Your Eyes '' ( 2002 ) Music video `` Ca n't Get You Out of My Head '' on
YouTube `` Ca n't Get You Out of My Head '' is a song recorded by Australian singer Kylie Minogue for her eighth studio album , titled Fever , which she
released in 2001 . The song was released in Australia by Parlophone as the lead single from the album on 8 September 2001 .
</item 1>

<item 2>
Can't Get You Out of My Head
Ca n't Get You Out of My Head - Wikipedia Ca n't Get You Out of My Head Jump to : navigation , search `` Ca n't Get You Out of My Head '' Single cover used for
CD # 02 and digital releases of the song .
</item 2>

<item 3>
Can't Get You Out of My Head
Jason Thompson from PopMatters described Minogue 's vocals as a `` sexual come on '' and called the song `` trim and funky , certainly something that could n't
miss anywhere . '' Dominique Leone from Pitchfork Media praised the commercial prospect of the song , saying that it `` exudes a catchiness that belies its
inherent simplicity , so reassuring during an era when chart acts sound increasingly baroque and producers race to see who can ape electronic music trends first
. '' Jim Farber from Entertainment Weekly said that the song `` fully lives up to its title '' with `` every sound a hook , '' and compared it to the works of
Andrea True . Michael Hubbard from MusicOMH labelled the song `` one of 2001 's best singles , '' saying that it `` predictably beat off lesser ' competition .
' '' In 2012 , The Guardian critic Everett True defined `` Ca n't Get You Out of My Head '' as `` one of those rare moments in pop : sleek and chic and stylish
and damnably danceable , but with a darker element hidden in plain sight . ''
</item 3>

<item 4>
Graph query row:
writer: Cathy Dennis
relationship: CREATED
work: Can't Get You Out of My Head
</item 4>

<item 5>
Can't Get You Out of My Head
Billboard 's Jason Lipshutz felt that `` the metallic production would n't carry quite as much of its impact if Minogue had attempted to outshine it ; wisely ,
her voice operates alongside it , finding renewed power in its drive '' , concluding that `` almost 15 years after its release , it still sounds fresh , forward
- thinking and alive '' . The Abbey Road Sessions -- version of the song received generally positive reviews . Tim Sendra from AllMusic felt that `` most
interesting reboot '' in the album took place on `` Ca n't Get You Out of My Head , '' saying that the `` insistent strings push the song along with a tightly
coiled electricity that is impossible to resist . '' He also picked the song as a highlight on the album . Sal Cinquemani from Slant Magazine chose the song as
one of the `` standouts '' on the album , saying that its arrangement `` compensate for the lack of synthetic dance beats and vocal effects . '' Tania Zeine
from ARIA Charts described the track as a `` powerful violin ballad with the accompaniment of a large orchestra throughout the remainder . ''
</item 5>

<item 6>
Can't Get You Out of My Head
On the chart date of 29 September 2001 , `` Ca n't Get You Out of My Head '' debuted at number one on the UK Singles Chart with first week sales of 306,000
units , while `` Not Such an Innocent Girl '' debuted at number six with first week sales of 35,000 units . It spent four weeks at number one , and a total of
25 weeks inside the top 40 on the chart . The song spent a record - breaking eight weeks at number one on the airplay chart of the country and became the first
to garner 3000 radio plays in a single week . Subsequently , it became the most - played song of 2001 in the region . `` Ca n't Get You Out of My Head '' was
certified platinum by the British Phonographic Industry for shipments of 600,000 units in 2001 . The certification was upgraded to double - platinum in 2015 ,
denoting shipments of 1,200,000 units .
</item 6>

<item 7>
Can't Get You Out of My Head
By using this site , you agree to the Terms of Use and Privacy Policy . Wikipedia ® is a registered trademark of the Wikimedia Foundation , Inc. , a non-profit
organization . About Wikipedia
</item 7>

<item 8>
Can't Get You Out of My Head
The music video served as an inspiration for Morley while writing his book Words and Music : the history of pop in the shape of a city . In the book , Morley ``
turned the lonely drive she ( Minogue ) made in the song 's video towards a city ( ... ) into a fictional history of music , '' referring to the opening
sequence of the music video . The critic takes a ride with Minogue through a city and encounters various musicians and artists like the ghost of Elvis Presley ,
and Madonna , Kraftwerk , and ( Ludwig ) Wittgenstein . Academics Diane Railton and Paul Weston , in their 2005 essay Naughty Girls and Red Blooded Women (
Representations of Female Heterosexuality in Music Video ) , contrasted the music video of `` Ca n't Get You Out of My Head '' with that of American singer
Beyoncé 's 2003 single `` Baby Boy . ''
</item 8>

<item 9>
Can't Get You Out of My Head
In late 2012 , `` Ca n't Get You Out of My Head '' was re-recorded by Minogue for inclusion in her orchestral compilation album , The Abbey Road Sessions . On
the album , Minogue reworked 16 of her past songs with an orchestra , which , according to Nick Levine from BBC Music , `` re-imagine them without the disco
glitz and vocal effects . '' The Abbey Road Sessions - version of `` Ca n't Get You Out of My Head '' features a `` more dramatic , fully fleshed out '' musical
arrangement , and follows a pizzicato playing technique , in which the strings of a string instrument are continuously plucked . Critical reception ( edit )
Minogue performing `` Ca n't Get You Out of My Head '' during her 2009 North American For You , For Me Tour . The song received overwhelming critical acclaim ,
subsequently being cited as one of the greatest songs of the 2000s . Chris True from AllMusic picked the song as a highlight of Fever , commenting that it ``
pulses and grooves like no other she 's ( Minogue 's ) recorded . ''
</item 9>

<item 10>
Can't Get You Out of My Head
: 26 Digital download `` Ca n't Get You Out of My Head '' -- 3 : 52 `` Boy '' -- 3 : 48 Charts ( edit ) Weekly charts ( edit ) Chart ( 2001 -- 02 ) Peak
position Australia ( ARIA ) Austria ( Ö3 Austria Top 40 ) Belgium ( Ultratop 50 Flanders ) Belgium ( Ultratop 50 Wallonia ) Brazil ( ABPD ) Canada ( Canadian
Hot 100 ) Denmark ( Tracklisten ) Finland ( Suomen virallinen lista ) 5 France ( SNEP ) Germany ( Official German Charts ) Greece ( IFPI Greece ) Ireland ( IRMA
) Italy ( FIMI ) Netherlands ( Single Top 100 ) New Zealand ( Recorded Music NZ ) Norway ( VG - lista ) Poland ( Polish Singles Chart ) Portugal ( Billboard )
Romania ( Romanian Top 100 ) Scotland ( Official Charts Company ) South Africa ( RiSA ) Spain ( PROMUSICAE ) Sweden ( Sverigetopplistan ) Switzerland (
Schweizer Hitparade ) UK Singles ( Official Charts Company ) US Billboard Hot 100 7 US Adult Top 40 ( Billboard ) 23 US Dance Club Songs ( Billboard )
</item 10>

<item 11>
Can't Get You Out of My Head
The music , excluding the guitar part , was programmed using Korg Triton workstation via MIDI . Dennis later remarked : `` Even though Kylie was n't the first
artist to be offered the song , I do n't believe it was meant to go to anyone other than Kylie , and I do n't believe anyone else would have done the incredible
job she did with it , with the video , looking super-hot ! '' Composition ( edit ) `` Ca n't Get You Out of My Head '' A 21 - second sample of `` Ca n't Get You
Out of My Head '' containing the hook and part of the chorus of the song . The song is known for its `` la la la '' hook . Problems playing this file ? See
media help . `` Ca n't Get You Out of My Head '' is a `` robotic '' midtempo dance - pop song , with a tempo of 126 beats per minute .
</item 11>

<item 12>
Can't Get You Out of My Head
The song was recorded using Cubase music software , which Davis ran on his Mac computer . Davis began playing an acoustic guitar and ran a 125 beats per minute
drum loop , on which Dennis , herself a singer who had enjoyed chart success in the United States , began singing the line `` I just ca n't get you out of my
head '' in the key of D minor . After three and a half hours , the demo was recorded and the vocals were laid afterwards . Dennis called their recording setup
for the song `` the most primitive set - up you could imagine ! Different producers work in different ways . But it 's good to be reminded you do n't have to be
reliant on equipment . A song is about melody and lyrics and being able to take something away in your memory that is going to haunt you . '' She also regarded
their production as a `` very natural and fluid process , '' saying : `` We know how hard we work sometimes to write songs and then spend months picking them to
pieces , but this was the easiest process , the chemicals were all happy and working together . ''
</item 12>

<item 13>
Can't Get You Out of My Head
In 2012 , Priya Elan from NME ranked the song at number four on his `` The Greatest Pop Songs in History '' list , saying : `` It was unlike any song I remember
hearing before . '' In 2012 , The Guardian included the song in their list of `` The Best Number One Records , '' labelling it to be `` sleek , Arctic - blue
minimalism , like an emotionally thwarted retelling of Donna Summer 's `` I Feel Love . '' In the same year , PRS for Music , a UK copyright collection society
and performance rights organisation which collects royalties on behalf of songwriters and composers , named `` Ca n't Get You Out of My Head '' the `` Most
Popular Song of the Decade '' as it received the highest airplay and live covers in the 2000s ( decade ) . Minogue performing `` Ca n't Get You Out of My Head
'' during her KylieX Tour ( 2008 ) .
</item 13>

<item 14>
Can't Get You Out of My Head
`` Limitless Joy : Kylie Minogue Interviewed '' . The Quietus . Retrieved 6 October 2013 . ^ Jump up to : `` I Wrote That : Ca n't Get You Out of My Head '' . M
Magazine . PRS for Music . 26 September 2011 . Retrieved 5 October 2013 . Jump up ^ `` The Kylie hit you ca n't get out of your head '' . BBC . 31 December 2011
. Retrieved 16 August 2013 . ^ Jump up to : Inglis , Sam ( May 2002 ) . `` People + Opinion : Rob Davis '' . Sound on Sound . SOS Publications Group . Archived
from the original on 2004 - 02 - 28 . Retrieved 25 June 2014 . Jump up ^ Dorian , Lynskey ( 21 May 2012 ) . `` The best No 1 records : Kylie Minogue -- Ca n't
Get You Out of My Head '' . The Guardian . Retrieved 22 July 2013 .
</item 14>

<item 15>
Graph query row:
writer: Rob Davis
relationship: CREATED
work: Can't Get You Out of My Head
</item 15>

<item 16>
Can't Get You Out of My Head
My A&R at the time , Miles Leonard and Jamie Nelson , said , `` We 've got something . Come into the office . We 've got to play you something . '' So I went to
the EMI office , and I had the same reaction you did , about 20 seconds in . I could n't even fathom what I was hearing . It just ... did something . I was
beside myself . Then at the end of the song , panic set in . I was saying `` Are you sure we 've got this song ? Do n't tell me that we do n't ! Is it secured ?
Can we have it ? '' And we did ! And that kick - started a whole different phase in my career . -- Minogue , about her reaction to hearing the demo of the song
. `` Ca n't Get You Out of My Head '' was jointly written , composed , and produced by Cathy Dennis and Rob Davis . Dennis and Davis had been brought together
by British artist manager Simon Fuller , who wanted the duo to come up with a song for British pop group S Club 7 .
</item 16>

<item 17>
Can't Get You Out of My Head
It was released on 17 September 2001 in the United Kingdom . In the United States , the single was released on 18 February 2002 . Jointly written , composed ,
and produced by Cathy Dennis and Rob Davis , `` Ca n't Get You Out of My Head '' is a midtempo dance - pop song which lyrically details its narrator 's
obsession towards her lover . The song is famous for its `` la la la '' hook . In addition to positive reviews from music critics , `` Ca n't Get You Out of My
Head '' found commercial success on a large scale . It peaked at number one on the charts of Austria , Belgium , France , Germany , Italy , Poland , Switzerland
, the United Kingdom , and every other European country excluding Finland . It also topped the charts of Minogue 's native country Australia , Canada and New
Zealand . In the United States , the song peaked at number seven on the US Billboard Hot 100 chart , becoming Minogue 's biggest hit in the region since `` The
Loco - Motion '' . `` Ca n't Get You Out of My Head '' reportedly reached number one in 40 countries across the globe .
</item 17>

<item 18>
Can't Get You Out of My Head
Through the lyrics of the song , its singer expresses an obsession with an anonymous figure . Dorian Lynskey from The Guardian termed the song a `` mystery ''
as Minogue never reveals the identity of her object of infatuation . The critic suggested that the person Minogue is referring to is either `` a partner , an
evasive one - night stand or someone who does n't know she exists . '' Writing for the same newspaper , Everett True identified a `` darker element '' in the
simple lyrics and felt this sentiment was echoed in Minogue 's restrained vocals . Further , True emphasised that while Minogue 's 1987 single `` I Should Be So
Lucky '' had presented an optimistic romantic future , `` Ca n't Get You Out of My Head '' focuses on an `` unhealthy '' and potentially destructive obsession .
He also noted that in the former song , Minogue played `` the wide - eyed ingénue with alacrity , '' but in the latter song she is aware of the harmful nature
of her infatuation , calling it a `` desire that is wholly dependent on her own self - control . ''
</item 18>

<item 19>
Can't Get You Out of My Head
The Guardian . Retrieved 22 July 2013 . Jump up ^ Ivan ( 28 February 2012 ) . `` Ten Years Gone : Kylie Minogue -- Fever '' . Hectic But Eclectic . Retrieved 4
August 2013 . ^ Jump up to : True , Chris . `` Fever - Kylie Minogue '' . AllMusic . Rovi Corporation . Retrieved 16 August 2013 . ^ Jump up to : `` Ca n't Get
You Out of My Head '' . Musicnotes.com . EMI Music Publishing . Retrieved 16 August 2013 . ^ Jump up to : Lynskey , Dorian ( 31 May 2012 ) . `` The best No 1
records : Kylie Minogue -- Ca n't Get You Out of My Head '' . The Guardian . Retrieved 16 August 2013 . ^ Jump up to : `` The People 's Songs - Ca n't Get You
Out of My Head '' . BBC . Retrieved 21 August 2013 .
</item 19>

<item 20>
Can't Get You Out of My Head
In 2013 , a survey of 700 people was conducted as part of the Manchester Science Festival to find out which song they considered the `` catchiest , '' and `` Ca
n't Get You Out of My Head '' topped the poll . Lee Barron , in his essay The Seven Ages of Kylie Minogue : Postmodernism , Identity , and Performative Mimicry
, noted that the song `` further established Minogue 's cultural and commercial relevance in the new millennium . '' He remarked that the song `` with its
hypnotic ' la la la ' refrain and the deceptively uncomplicated , catchily repetitive beats and synth - sound , marked yet another clearly defined image
transformation from the camp - infused Light Years to an emphasis upon a cool , machine - like sexuality , a trait clearly identifiable within the promotional
video for ' Ca n't Get You Out of My Head . '
</item 20>
=== END ITEM id=fcc19b08aea3a534 ===

=== ITEM id=982b91df59545cc8 ===
Gold sentences and facts:
Sentence 0: Country Name of animal Scientific name Pictures Ref . Algeria Fennec fox Vulpes zerda Angola Red - crested turaco ( national bird ) Tauraco erythrolophus Anguilla Zenaida dove Zenaida aurita Antigua and Barbuda Fallow deer ( national animal ) Dama dama Frigate ( national bird ) Fregata magnificens Hawksbill turtle ( national sea creature ) Eretmochelys imbricata Argentina Rufous hornero Furnarius rufus Australia Red kangaroo ( national animal ) Macropus rufus Emu ( national bird ) Dromaius novaehollandiae Austria Black eagle Ictinaetus malaiensis Azerbaijan Karabakh horse Equus ferus caballus Bangladesh Royal Bengal tiger ( national animal ) Panthera tigris tigris Magpie robin ( national bird ) Copsychus saularis Ilish ( national fish ) Tenualosa ilisha Belarus European bison Bison bonasus Belgium Lion ( heraldic Leo Belgicus ) Panthera leo Belize Baird 's tapir ( national animal ) Tapirus bairdii Keel - billed toucan ( national bird ) Ramphastos sulfuratus Bhutan Druk Mythical Takin Budorcas taxicolor Brazil Rufous - bellied thrush Turdus rufiventris Cambodia Kouprey Bos sauveli Canada North American beaver ( sovereignty animal symbol ) Castor canadensis Canadian horse ( national horse ) Equus ferus caballus China Giant panda ( national animal ) Ailuropoda melanoleuca Chinese dragon ( national animal ) Mythical Red - crowned crane ( national bird ) Grus japonensis Democratic Republic of the Congo Okapi Okapia johnstoni Colombia Andean condor Vultur gryphus Costa Rica Yigüirro ( national bird ) Turdus grayi White - tailed deer ( national animal ) Odocoileus virginianus West Indian manatee ( national aquatic animal ) Trichechus manatus Croatia Pine marten Martes martes Cuba Cuban trogon Priotelus temnurus Cyprus Cypriot mouflon Ovis orientalis Czech Republic Double - tailed lion Mythical Denmark Mute swan ( national bird ) Cygnus olor Small tortoiseshell ( national butterfly ) Aglais urticae Egypt Steppe eagle Aquila nipalensis Estonia Barn swallow ( national bird ) Hirundo rustica Eritrea Arabian camel Camelus dromedarius Ethiopia Lion Panthera leo Faroe Islands Eurasian oystercatcher ( national bird ) Haematopus ostralgus Finland Brown bear ( national animal ) Ursus arctos Whooper swan ( national bird ) Cygnus cygnus Holly blue ( national butterfly ) Celastrina argiolus European perch ( national fish ) Perca fluviatilis Seven - spot ladybird ( national insect ) Coccinella septempunctata France Gallic rooster Gallus gallus domesticus Germany Unspecified Eagle Members of Accipitridae Greece Phoenix Mythical Dolphins Delphinus Guatemala Quetzal Pharomachrus mocinno Haiti Hispaniolan Trogan Priotelus roseigaster Honduras White - tailed deer Odocoileus virginianus Hungary Turul Mythical ( most probably Falco cherrug ) Iceland Gyrfalcon Falco rusticolus India Bengal tiger ( National predator ) Panthera tigris tigris Indian peafowl ( National bird ) Pavo cristatus King cobra ( National reptile ) Ophiophagus hannah Ganges river dolphin ( National aquatic animal ) Platanista gangetica gangetica Indian elephant ( National heritage animal ) Elephas maximus indicus Indonesia Komodo dragon ( national animal ) Varanus komodoensis Garuda ( historic national animal ) Mythical Iran Persian lion Panthera leo persica Iraq Chukar partridge Alectoris chukar Goat ( KRG ) Capra aegagrus Israel Hoopoe ( national bird ) Upupa epops Jamaica Red - billed streamertail Trochilus polytmus Japan Green pheasant ( national bird ) Phasianus versicolor Carp ( national fish ) Cyprinus carpio Latvia White wagtail ( national bird ) Motacilla alba Two - spotted ladybird ( national insect ) Adalia bipunctata Lithuania White stork Ciconia ciconia Macedonia Lion ( in Macedonian heraldry ) Panthera leo Madagascar Zebu ( in Malagasy heraldry ) Bos primigenius indicus Ring - tailed lemur ( national animal ) Lemur catta Malaysia Malayan tiger ( national animal ) Panthera tigris jacksoni Malta Pharaoh Hound ( national animal ) Canis lupus familiaris ( 1 ) Moldova Aurochs ( national animal ) Bos primigenius Mauritius Dodo Raphus cucullatus Mexico Golden eagle ( national animal ) Aquila chrysaetos Xoloitzcuintli ( national dog ) Canis lupus familiaris Jaguar ( national mammal ) Panthera onca Grasshopper ( national arthropod ) Sphenarium purpurascens Vaquita ( national marine mammal ) Phocoena sinus Nepal Cow ( national animal ) Bos taurus indicus Danphe ( national bird ) Lophophorus impejanus Netherlands Lion ( heraldic symbol ) Panthera leo Black - tailed godwit ( national bird ) Limosa limosa New Zealand Kiwi Apteryx sp . North Korea Chollima Mythical Norway Lion ( royal national animal ) Panthera leo White - throated dipper ( national bird ) Cinclus cinclus Fjord horse ( national horse ) Equus ferus caballus Oman Arabian oryx ( national animal ) Oryx leucoryx Pakistan Markhor ( National animal ) Capra falconeri Indus river dolphin ( National aquatic mammal ) Platanista indicus minor minor Chukar ( National bird ) Alectoris chukar Indus crocodile ( National reptile ) Crocodylus palustris Shaheen falcon ( Heritage bird ) Falco peregrinus peregrinator Snow leopard ( National predator ) Panthera uncia Panama Harpy eagle Harpia harpyja Papua New Guinea Dugong ( national marine mammal ) Dugong dugon Peru Vicuña ( national animal ) Vicugna vicugna Philippines Carabao ( national animal ) Bubalus bubalis Philippine eagle ( national bird ) Pithecophaga jefferyi Poland White - tailed eagle ( national bird ) Haliaeetus albicilla White stork ( national bird ) Ciconia ciconia European bison ( national animal ) Bison bonasus Qatar Arabian oryx Oryx leucoryx Romania Lynx Lynx lynx Russia Eurasian brown bear Ursus arctos arctos Rwanda Leopard Panthera pardus Saint Vincent and the Grenadines Saint Vincent amazon Amazona guildingii Serbia Wolf Canis lupus lupus White eagle Mythical Lynx Lynx lynx Somalia Leopard ( national animal ) Panthera pardus South Africa Springbok ( national animal ) Antidorcas marsupialis Blue crane ( national bird ) Anthropoides paradiseus Galjoen ( national fish ) Dichistius capensis South Korea Siberian tiger Panthera tigris altaica Korean magpie ( national bird ) Pica ( pica ) sericea Sri Lanka Sri Lankan junglefowl ( national bird ) Gallus lafayettii Tanzania Giraffe Giraffa camelopardalis Thailand Elephant Elephas maximus United Arab Emirates Arabian oryx ( national animal ) Oryx leucoryx Peregrine falcon ( national bird ) Falco peregrinus United Kingdom Lion ( United Kingdom , England , Scotland , Wales ) Panthera leo Bulldog ( Britain as `` British Bulldog '' ) Canis lupus familiaris Red kite ( Wales ) Milvus milvus Unicorn ( Scotland ) Mythical Y Ddraig Goch ( Welsh Dragon Wales ) Mythical United States Bald eagle ( national bird ) Haliaeetus leucocephalus American bison ( national mammal ) Bison bison
  Fact 0.0: In Algeria, the Fennec fox (Vulpes zerda) is listed as the animal.
  Fact 0.1: In Angola, the Red-crested turaco (Tauraco erythrolophus) is listed as the national bird.
  Fact 0.2: In Anguilla, the Zenaida dove (Zenaida aurita) is listed.
  Fact 0.3: In Antigua and Barbuda, the Fallow deer (Dama dama) is listed as the national animal.
  Fact 0.4: In Antigua and Barbuda, the Frigate (Fregata magnificens) is listed as the national bird.
  Fact 0.5: In Antigua and Barbuda, the Hawksbill turtle (Eretmochelys imbricata) is listed as the national sea creature.
  Fact 0.6: In Argentina, the Rufous hornero (Furnarius rufus) is listed.
  Fact 0.7: In Australia, the Red kangaroo (Macropus rufus) is listed as the national animal.
  Fact 0.8: In Australia, the Emu (Dromaius novaehollandiae) is listed as the national bird.
  Fact 0.9: In Austria, the Black eagle (Ictinaetus malaiensis) is listed.
  Fact 0.10: In Azerbaijan, the Karabakh horse (Equus ferus caballus) is listed.
  Fact 0.11: In Bangladesh, the Royal Bengal tiger (Panthera tigris tigris) is listed as the national animal.
  Fact 0.12: In Bangladesh, the Magpie robin (Copsychus saularis) is listed as the national bird.
  Fact 0.13: In Bangladesh, the Ilish (Tenualosa ilisha) is listed as the national fish.
  Fact 0.14: In Belarus, the European bison (Bison bonasus) is listed.
  Fact 0.15: In Belgium, the Lion (Panthera leo) is listed as the heraldic Leo Belgicus.
  Fact 0.16: In Belize, Baird's tapir (Tapirus bairdii) is listed as the national animal.
  Fact 0.17: In Belize, the Keel-billed toucan (Ramphastos sulfuratus) is listed as the national bird.
  Fact 0.18: In Bhutan, the Druk is listed as a mythical animal.
  Fact 0.19: In Bhutan, the Takin (Budorcas taxicolor) is listed.
  Fact 0.20: In Brazil, the Rufous-bellied thrush (Turdus rufiventris) is listed.
  Fact 0.21: In Cambodia, the Kouprey (Bos sauveli) is listed.
  Fact 0.22: In Canada, the North American beaver (Castor canadensis) is listed as the sovereignty animal symbol.
  Fact 0.23: In Canada, the Canadian horse (Equus ferus caballus) is listed as the national horse.
  Fact 0.24: In China, the Giant panda (Ailuropoda melanoleuca) is listed as the national animal.
  Fact 0.25: In China, the Chinese dragon is listed as a mythical national animal.
  Fact 0.26: In China, the Red-crowned crane (Grus japonensis) is listed as the national bird.
  Fact 0.27: In the Democratic Republic of the Congo, the Okapi (Okapia johnstoni) is listed.
  Fact 0.28: In Colombia, the Andean condor (Vultur gryphus) is listed.
  Fact 0.29: In Costa Rica, the Yigüirro (Turdus grayi) is listed as the national bird.
  Fact 0.30: In Costa Rica, the White-tailed deer (Odocoileus virginianus) is listed as the national animal.
  Fact 0.31: In Costa Rica, the West Indian manatee (Trichechus manatus) is listed as the national aquatic animal.
  Fact 0.32: In Croatia, the Pine marten (Martes martes) is listed.
  Fact 0.33: In Cuba, the Cuban trogon (Priotelus temnurus) is listed.
  Fact 0.34: In Cyprus, the Cypriot mouflon (Ovis orientalis) is listed.
  Fact 0.35: In the Czech Republic, the Double-tailed lion is listed as a mythical animal.
  Fact 0.36: In Denmark, the Mute swan (Cygnus olor) is listed as the national bird.
  Fact 0.37: In Denmark, the Small tortoiseshell (Aglais urticae) is listed as the national butterfly.
  Fact 0.38: In Egypt, the Steppe eagle (Aquila nipalensis) is listed.
  Fact 0.39: In Estonia, the Barn swallow (Hirundo rustica) is listed as the national bird.
  Fact 0.40: In Eritrea, the Arabian camel (Camelus dromedarius) is listed.
  Fact 0.41: In Ethiopia, the Lion (Panthera leo) is listed.
  Fact 0.42: In the Faroe Islands, the Eurasian oystercatcher (Haematopus ostralgus) is listed as the national bird.
  Fact 0.43: In Finland, the Brown bear (Ursus arctos) is listed as the national animal.
  Fact 0.44: In Finland, the Whooper swan (Cygnus cygnus) is listed as the national bird.
  Fact 0.45: In Finland, the Holly blue (Celastrina argiolus) is listed as the national butterfly.
  Fact 0.46: In Finland, the European perch (Perca fluviatilis) is listed as the national fish.
  Fact 0.47: In Finland, the Seven-spot ladybird (Coccinella septempunctata) is listed as the national insect.
  Fact 0.48: In France, the Gallic rooster (Gallus gallus domesticus) is listed.
  Fact 0.49: In Germany, the Unspecified Eagle (a member of Accipitridae) is listed.
  Fact 0.50: In Greece, the Phoenix is listed as a mythical animal.
  Fact 0.51: In Greece, the Dolphins (Delphinus) are listed.
  Fact 0.52: In Guatemala, the Quetzal (Pharomachrus mocinno) is listed.
  Fact 0.53: In Haiti, the Hispaniolan Trogan (Priotelus roseigaster) is listed.
  Fact 0.54: In Honduras, the White-tailed deer (Odocoileus virginianus) is listed.
  Fact 0.55: In Hungary, the Turul is listed as a mythical animal, most probably Falco cherrug.
  Fact 0.56: In Iceland, the Gyrfalcon (Falco rusticolus) is listed.
  Fact 0.57: In India, the Bengal tiger (Panthera tigris tigris) is listed as the National predator.
  Fact 0.58: In India, the Indian peafowl (Pavo cristatus) is listed as the National bird.
  Fact 0.59: In India, the King cobra (Ophiophagus hannah) is listed as the National reptile.
  Fact 0.60: In India, the Ganges river dolphin (Platanista gangetica gangetica) is listed as the National aquatic animal.
  Fact 0.61: In India, the Indian elephant (Elephas maximus indicus) is listed as the National heritage animal.
  Fact 0.62: In Indonesia, the Komodo dragon (Varanus komodoensis) is listed as the national animal.
  Fact 0.63: In Indonesia, the Garuda is listed as the historic national animal, a mythical one.
  Fact 0.64: In Iran, the Persian lion (Panthera leo persica) is listed.
  Fact 0.65: In Iraq, the Chukar partridge (Alectoris chukar) is listed.
  Fact 0.66: In Iraq, the Goat (Capra aegagrus) is listed for KRG.
  Fact 0.67: In Israel, the Hoopoe (Upupa epops) is listed as the national bird.
  Fact 0.68: In Jamaica, the Red-billed streamertail (Trochilus polytmus) is listed.
  Fact 0.69: In Japan, the Green pheasant (Phasianus versicolor) is listed as the national bird.
  Fact 0.70: In Japan, the Carp (Cyprinus carpio) is listed as the national fish.
  Fact 0.71: In Latvia, the White wagtail (Motacilla alba) is listed as the national bird.
  Fact 0.72: In Latvia, the Two-spotted ladybird (Adalia bipunctata) is listed as the national insect.
  Fact 0.73: In Lithuania, the White stork (Ciconia ciconia) is listed.
  Fact 0.74: In Macedonia, the Lion (Panthera leo) is listed as the animal in Macedonian heraldry.
  Fact 0.75: In Madagascar, the Zebu (Bos primigenius indicus) is listed as the animal in Malagasy heraldry.
  Fact 0.76: In Madagascar, the Ring-tailed lemur (Lemur catta) is listed as the national animal.
  Fact 0.77: In Malaysia, the Malayan tiger (Panthera tigris jacksoni) is listed as the national animal.
  Fact 0.78: In Malta, the Pharaoh Hound (Canis lupus familiaris) is listed as the national animal, with reference 1.
  Fact 0.79: In Moldova, the Aurochs (Bos primigenius) is listed as the national animal.
  Fact 0.80: In Mauritius, the Dodo (Raphus cucullatus) is listed.
  Fact 0.81: In Mexico, the Golden eagle (Aquila chrysaetos) is listed as the national animal.
  Fact 0.82: In Mexico, the Xoloitzcuintli (Canis lupus familiaris) is listed as the national dog.
  Fact 0.83: In Mexico, the Jaguar (Panthera onca) is listed as the national mammal.
  Fact 0.84: In Mexico, the Grasshopper (Sphenarium purpurascens) is listed as the national arthropod.
  Fact 0.85: In Mexico, the Vaquita (Phocoena sinus) is listed as the national marine mammal.
  Fact 0.86: In Nepal, the Cow (Bos taurus indicus) is listed as the national animal.
  Fact 0.87: In Nepal, the Danphe (Lophophorus impejanus) is listed as the national bird.
  Fact 0.88: In the Netherlands, the Lion (Panthera leo) is listed as the heraldic symbol.
  Fact 0.89: In the Netherlands, the Black-tailed godwit (Limosa limosa) is listed as the national bird.
  Fact 0.90: In New Zealand, the Kiwi (Apteryx sp.) is listed.
  Fact 0.91: In North Korea, the Chollima is listed as a mythical animal.
  Fact 0.92: In Norway, the Lion (Panthera leo) is listed as the royal national animal.
  Fact 0.93: In Norway, the White-throated dipper (Cinclus cinclus) is listed as the national bird.
  Fact 0.94: In Norway, the Fjord horse (Equus ferus caballus) is listed as the national horse.
  Fact 0.95: In Oman, the Arabian oryx (Oryx leucoryx) is listed as the national animal.
  Fact 0.96: In Pakistan, the Markhor (Capra falconeri) is listed as the National animal.
  Fact 0.97: In Pakistan, the Indus river dolphin (Platanista indicus minor minor) is listed as the National aquatic mammal.
  Fact 0.98: In Pakistan, the Chukar (Alectoris chukar) is listed as the National bird.
  Fact 0.99: In Pakistan, the Indus crocodile (Crocodylus palustris) is listed as the National reptile.
  Fact 0.100: In Pakistan, the Shaheen falcon (Falco peregrinus peregrinator) is listed as the Heritage bird.
  Fact 0.101: In Pakistan, the Snow leopard (Panthera uncia) is listed as the National predator.
  Fact 0.102: In Panama, the Harpy eagle (Harpia harpyja) is listed.
  Fact 0.103: In Papua New Guinea, the Dugong (Dugong dugon) is listed as the national marine mammal.
  Fact 0.104: In Peru, the Vicuña (Vicugna vicugna) is listed as the national animal.
  Fact 0.105: In the Philippines, the Carabao (Bubalus bubalis) is listed as the national animal.
  Fact 0.106: In the Philippines, the Philippine eagle (Pithecophaga jefferyi) is listed as the national bird.
  Fact 0.107: In Poland, the White-tailed eagle (Haliaeetus albicilla) is listed as the national bird.
  Fact 0.108: In Poland, the White stork (Ciconia ciconia) is listed as the national bird.
  Fact 0.109: In Poland, the European bison (Bison bonasus) is listed as the national animal.
  Fact 0.110: In Qatar, the Arabian oryx (Oryx leucoryx) is listed.
  Fact 0.111: In Romania, the Lynx (Lynx lynx) is listed.
  Fact 0.112: In Russia, the Eurasian brown bear (Ursus arctos arctos) is listed.
  Fact 0.113: In Rwanda, the Leopard (Panthera pardus) is listed.
  Fact 0.114: In Saint Vincent and the Grenadines, the Saint Vincent amazon (Amazona guildingii) is listed.
  Fact 0.115: In Serbia, the Wolf (Canis lupus lupus) is listed.
  Fact 0.116: In Serbia, the White eagle is listed as a mythical animal.
  Fact 0.117: In Serbia, the Lynx (Lynx lynx) is listed.
  Fact 0.118: In Somalia, the Leopard (Panthera pardus) is listed as the national animal.
  Fact 0.119: In South Africa, the Springbok (Antidorcas marsupialis) is listed as the national animal.
  Fact 0.120: In South Africa, the Blue crane (Anthropoides paradiseus) is listed as the national bird.
  Fact 0.121: In South Africa, the Galjoen (Dichistius capensis) is listed as the national fish.
  Fact 0.122: In South Korea, the Siberian tiger (Panthera tigris altaica) is listed.
  Fact 0.123: In South Korea, the Korean magpie (Pica (pica) sericea) is listed as the national bird.
  Fact 0.124: In Sri Lanka, the Sri Lankan junglefowl (Gallus lafayettii) is listed as the national bird.
  Fact 0.125: In Tanzania, the Giraffe (Giraffa camelopardalis) is listed.
  Fact 0.126: In Thailand, the Elephant (Elephas maximus) is listed.
  Fact 0.127: In the United Arab Emirates, the Arabian oryx (Oryx leucoryx) is listed as the national animal.
  Fact 0.128: In the United Arab Emirates, the Peregrine falcon (Falco peregrinus) is listed as the national bird.
  Fact 0.129: In the United Kingdom, the Lion (Panthera leo) is listed for the United Kingdom, England, Scotland and Wales.
  Fact 0.130: In the United Kingdom, the Bulldog (Canis lupus familiaris) is listed as Britain, called the British Bulldog.
  Fact 0.131: In the United Kingdom, the Red kite (Milvus milvus) is listed for Wales.
  Fact 0.132: In the United Kingdom, the Unicorn is listed as a mythical animal for Scotland.
  Fact 0.133: In the United Kingdom, the Y Ddraig Goch (Welsh Dragon) is listed as a mythical animal for Wales.
  Fact 0.134: In the United States, the Bald eagle (Haliaeetus leucocephalus) is listed as the national bird.
  Fact 0.135: In the United States, the American bison (Bison bison) is listed as the national mammal.

Retrieved items:
<item 1>
Roosevelt Corollary
Central Belize Costa Rica El Salvador Guatemala Honduras Nicaragua Panama Northern Bermuda Canada trade relations Mexico South Argentina Bolivia Brazil Chile
Colombia Ecuador Guyana Paraguay Peru Suriname Uruguay Venezuela Asia Central Kazakhstan Kyrgyzstan Tajikistan Turkmenistan Uzbekistan East China Hong Kong
Japan Macau Mongolia North Korea South Korea Taiwan South Afghanistan Bangladesh Bhutan India Maldives Nepal Pakistan ( military relations ) Sri Lanka Southeast
Brunei Burma Cambodia East Timor Indonesia Laos Malaysia Philippines Singapore Thailand Vietnam West Armenia Azerbaijan Bahrain Cyprus Georgia Iran Iraq Israel
military relations Jordan Kuwait Lebanon Oman Palestine Qatar Saudi Arabia Syria Turkey United Arab Emirates Yemen Europe East Belarus Bulgaria Czech Republic
Hungary Moldova Poland Romania Russia Slovakia Ukraine North Denmark Estonia Finland Iceland Ireland Latvia Lithuania Norway Sweden United Kingdom South Andorra
Albania Bosnia and Herzegovina Croatia Greece Italy Kosovo Macedonia Malta Montenegro Portugal San Marino Serbia Slovenia Spain Vatican City West Austria
Belgium France Germany Liechtenstein Luxembourg Monaco Netherlands Switzerland Oceania Australia Fiji Kiribati Marshall Islands Micronesia Nauru New Zealand
Palau Papua New Guinea Samoa Solomon Islands Tonga Tuvalu Vanuatu Former states Kingdom of Hawaii Republic of Texas Russian Empire Soviet Union Multilateral
relations Arab League Commonwealth of Nations European Union Latin America United Nations Third Border Initiative International organizations ( hide ) Doctrines
,
</item 1>

<item 2>
List of national animals
List of National Animals - wikipedia List of National Animals Jump to : navigation , search This article is incomplete . Please help to improve it , or discuss
the issue on the talk page . ( June 2017 ) This is a list of national animals . National animals Country Name of animal Scientific name Pictures Ref . Algeria
Fennec fox Vulpes zerda Angola Red - crested turaco ( national bird ) Tauraco erythrolophus Anguilla Zenaida dove Zenaida aurita Antigua and Barbuda Fallow deer
( national animal ) Dama dama Frigate ( national bird ) Fregata magnificens Hawksbill turtle ( national sea creature ) Eretmochelys imbricata Argentina Rufous
hornero Furnarius rufus Australia Red kangaroo ( national animal ) Macropus rufus Emu ( national bird ) Dromaius novaehollandiae Austria Black eagle Ictinaetus
malaiensis Azerbaijan Karabakh horse Equus ferus caballus Bangladesh Royal Bengal tiger ( national animal ) Panthera tigris tigris Magpie robin ( national bird
) Copsychus saularis Ilish ( national fish )
</item 2>

<item 3>
List of national animals
Jump up ^ `` National Symbols of Pakistan '' . Government of Pakistan . Archived from the original on 27 August 2013 . Retrieved 23 August 2013 . Jump up ^
Hudson , Brydget E.T. ( 1981 ) . `` Interview and Aerial Survey Data in Relation to Resource Management of the Dugong in Manus Province , Papua New Guinea '' .
Bulletin of Marine Science . University of Miami . 31 ( 3 ) : 662 -- 672 . Retrieved 4 July 2011 . Jump up ^ `` Ten Unusual National Animals That Rival the
Unicorn - 9 of 10 '' . smithsonianmag.com . Retrieved 2014 - 10 - 03 . Jump up ^ Aquino , Dante M. ; Persoon , Gerald A. ( 2013 ) . `` Tradition and Change :
Beer Consumption in Northeast Luzon , Philippines '' . In Schiefenhovel , Wulf ; Macbeth , Helen . Liquid Bread : Beer and Brewing in Cross-Cultural Perspective
. Volume 7 of Anthropology of Food & Nutrition . Berghahn Books .
</item 3>

<item 4>
List of national animals
Vicugna vicugna Philippines Carabao ( national animal ) Bubalus bubalis Philippine eagle ( national bird ) Pithecophaga jefferyi Poland White - tailed eagle (
national bird ) Haliaeetus albicilla White stork ( national bird ) Ciconia ciconia European bison ( national animal ) Bison bonasus Qatar Arabian oryx Oryx
leucoryx Romania Lynx Lynx lynx Russia Eurasian brown bear Ursus arctos arctos Rwanda Leopard Panthera pardus Saint Vincent and the Grenadines Saint Vincent
amazon Amazona guildingii Serbia Wolf Canis lupus lupus White eagle Mythical Lynx Lynx lynx Somalia Leopard ( national animal ) Panthera pardus South Africa
Springbok ( national animal ) Antidorcas marsupialis Blue crane ( national bird ) Anthropoides paradiseus Galjoen ( national fish ) Dichistius capensis South
Korea Siberian tiger Panthera tigris altaica Korean magpie ( national bird ) Pica ( pica ) sericea Sri Lanka Sri Lankan junglefowl ( national bird ) Gallus
lafayettii Tanzania Giraffe Giraffa camelopardalis Thailand Elephant
</item 4>

<item 5>
List of national animals
ISBN 978 - 0 - 313 - 34498 - 5 . Retrieved 2 January 2012 . Jump up ^ `` 12 countries that have cooler national animals than the United States '' .
globalpost.com . Retrieved 3 October 2014 . Jump up ^ `` National Animals : The Legendary , Extinct and Imaginary - 8 of 9 '' . abcnews.go.com . Retrieved 2014
- 10 - 03 . ^ Jump up to : `` Ten Unusual National Animals That Rival the Unicorn - 3 of 10 '' . Retrieved 2017 - 08 - 25 . Jump up ^ Shrestha , Nanda R. ( 2002
) . Nepal and Bangladesh : a global studies handbook . ABC - CLIO . p. 163 . ISBN 978 - 1 - 57607 - 285 - 1 . Retrieved 1 January 2012 . Jump up ^ `` Galliforms
and Pheasants '' . Archived from the original on 2007 - 01 - 12 .
</item 5>

<item 6>
List of national animals
Greece Phoenix Mythical Dolphins Delphinus Guatemala Quetzal Pharomachrus mocinno Haiti Hispaniolan Trogan Priotelus roseigaster Honduras White - tailed deer
Odocoileus virginianus Hungary Turul Mythical ( most probably Falco cherrug ) Iceland Gyrfalcon Falco rusticolus India Bengal tiger ( National predator )
Panthera tigris tigris Indian peafowl ( National bird ) Pavo cristatus King cobra ( National reptile ) Ophiophagus hannah Ganges river dolphin ( National
aquatic animal ) Platanista gangetica gangetica Indian elephant ( National heritage animal ) Elephas maximus indicus Indonesia Komodo dragon ( national animal )
Varanus komodoensis Garuda ( historic national animal ) Mythical Iran Persian lion Panthera leo persica Iraq Chukar partridge Alectoris chukar Goat ( KRG )
Capra aegagrus Israel Hoopoe ( national bird ) Upupa epops Jamaica Red - billed streamertail Trochilus polytmus Japan Green pheasant ( national bird ) Phasianus
versicolor Carp ( national fish ) Cyprinus carpio Latvia White wagtail (
</item 6>

<item 7>
List of national animals
United States Government Printing Office . Retrieved 12 April 2016 . Jump up ^ A symbol of hope : US government designates bison as the national mammal Jump up
^ Obama Makes North American Bison National Mammal National symbols ( list ) Topics Coat of arms Colour Dish Emblem Epic Flower Myth Patron saint
Personification National poetry Poets Sport Lists Animals Birds Anthems Dances Founders Fruits Instruments Liquors Mottos Parks Trees Galleries Country coats of
arms State flags Retrieved from `` https://en.wikipedia.org/w/index.
</item 7>

<item 8>
List of national animals
Magpie robin ( national bird ) Copsychus saularis Ilish ( national fish ) Tenualosa ilisha Belarus European bison Bison bonasus Belgium Lion ( heraldic Leo
Belgicus ) Panthera leo Belize Baird 's tapir ( national animal ) Tapirus bairdii Keel - billed toucan ( national bird ) Ramphastos sulfuratus Bhutan Druk
Mythical Takin Budorcas taxicolor Brazil Rufous - bellied thrush Turdus rufiventris Cambodia Kouprey Bos sauveli Canada North American beaver ( sovereignty
animal symbol ) Castor canadensis Canadian horse ( national horse ) Equus ferus caballus China Giant panda ( national animal ) Ailuropoda melanoleuca Chinese
dragon ( national animal ) Mythical Red - crowned crane ( national bird ) Grus japonensis Democratic Republic of the Congo Okapi Okapia johnstoni Colombia
Andean condor Vultur gryphus Costa Rica Yigüirro ( national bird ) Turdus grayi White - tailed deer ( national animal ) Odocoileus virginianus West Indian
manatee ( national aquatic animal ) Trichechus manatus Croatia Pine
</item 8>

<item 9>
Agriculture in India
Reserve Bank of India Governors India Government Mint Financial services Banking Banks Insurance Bombay Stock Exchange National Stock Exchange Multi Commodity
Exchange Bullion Black money Stock exchanges History Economic development Economic liberalisation Licence Raj Green revolution Government initiatives Numbering
system People Billionaires Businesspeople Demography Income Poverty Labour law Pensions EPFO NPS PPF States Andhra Pradesh Assam Bihar Delhi Goa Gujarat Haryana
Himachal Pradesh Jammu and Kashmir Karnataka Kerala Madhya Pradesh Maharashtra Mizoram Odisha Punjab Rajasthan Tamil Nadu Telangana Uttarakhand Uttar Pradesh
West Bengal Sectors Agriculture Livestock Fishing Automotive Defence Construction Education Energy Nuclear Solar Wind Entertainment Forestry Gambling Healthcare
Information technology Media Cinema Television Printing Mining Coal Iron and Steel Pharmaceuticals Retail Science and technology Biotechnology
Telecommunications Textiles Tourism Transport Aviation Civil Ports Rail Utilities Electricity Water Commons Wikiquotes Agriculture in Asia Sovereign states
Afghanistan Armenia Azerbaijan Bahrain Bangladesh Bhutan Brunei Cambodia China Cyprus East Timor ( Timor - Leste ) Egypt Georgia India Indonesia Iran Iraq
Israel Japan Jordan Kazakhstan North Korea South Korea Kuwait Kyrgyzstan Laos Lebanon Malaysia Maldives Mongolia Myanmar Nepal Oman Pakistan Philippines Qatar
Russia Saudi Arabia Singapore Sri Lanka Syria Tajikistan Thailand Turkey Turkmenistan United Arab Emirates Uzbekistan Vietnam Yemen States with limited
recognition Abkhazia
</item 9>

<item 10>
List of national animals
Canadian Heritage . 2016 . Retrieved 1 December 2016 . Jump up ^ `` National Symbols of China '' . 123independenceday.com . Jump up ^ `` China National Symbols
'' . worldatlast.com. 2015 . Retrieved 2017 - 03 - 28 . Jump up ^ `` China Considers Red - crowned Crane for National Bird '' . www.china.org.cn . Jump up ^ ``
El cóndor , ave nacional - banrepcultural.org '' . Jump up ^ `` 16 de diciembre : Declaración del yigüirro como ave nacional de Costa Rica '' . Jump up ^ `` El
Venado Cola Blanca , Símbolo Nacional de la Fauna Silvestre '' . Jump up ^ `` Manatee Now Costa Rica 's New National Symbol '' . QCOSTARICA . Archived from the
original on 14 September 2014 . Jump up ^ Bousfield , Jonathan ( 2003 ) . Croatia . Rough Guides . p. 72 . ISBN 1843530848 .
</item 10>

<item 11>
List of national animals
Jump up ^ Jon Eldridge . `` Primeval Poland : where the bison roam '' . theguardian.com . Retrieved 2016 - 10 - 10 . Jump up ^ `` Poland '' . allaboutbison.com
. Retrieved 2016 - 10 - 10 . Jump up ^ Tamra Orr ( 30 June 2008 ) . Qatar . Marshall Cavendish . p. 13 . ISBN 978 - 0 - 7614 - 2566 - 3 . Retrieved 30 July 2011
. Jump up ^ `` Animalul national - Rasul - Sapte simboluri nationale ale Romaniei mai putin cunoscute '' . 9AM . Jump up ^ `` Birobidjan , Russia Beaverton 's
sister city since 1990 '' . The City of Beaverton . Retrieved 2017 - 01 - 23 . Jump up ^ `` Rwanda State Symbols , Song , Flag , and More '' . worldatlas.com .
Retrieved 2013 - 03 - 21 .
</item 11>

<item 12>
List of national animals
Tanzania Government Portal . Retrieved 14 January 2015 . Jump up ^ Foley , Charles ; Foley , Lara ; Lobora , Alex ; De Luca , Daniela ; Msuha , Maurus ;
Davenport , Tim R.B. ; Durant , Sarah M. ( 8 June 2014 ) . A Field Guide to the Larger Mammals of Tanzania . Princeton University Press . pp. 179 -- . ISBN 978
- 1 - 4008 - 5280 - 2 . Jump up ^ Knappert , Jan ( 1987 ) . East Africa : Kenya , Tanzania & Uganda . New Delhi : Vikas Pub . p. 57 . ISBN 0 - 7069 - 2822 - 9 .
Retrieved 28 June 2011 . Jump up ^ `` The government gazette about National symbols of Thailand '' ( PDF ) . Royal Thai Government Gazette. 118 ( 99D ) : 1 . 11
December 2001 . ^ Jump up to : `` The UAE National Symbols ... '' TEACH United Arab Emirates . Jess Jumeira School .
</item 12>

<item 13>
Beijing
The Fragrant Hills ( Xiangshan ) is a popular scenic public park that consists of natural landscaped areas as well as traditional and cultural relics . The
Beijing Botanical Garden exhibits over 6,000 species of plants , including a variety of trees , bushes and flowers , and an extensive peony garden . The
Taoranting , Longtan , Chaoyang , Haidian , Milu Yuan and Zizhu Yuan parks are some of the notable recreational parks in the city . The Beijing Zoo is a center
of zoological research that also contains rare animals from various continents , including the Chinese giant panda . There are 144 museums and galleries ( as of
June 2008 ) in the city . In addition to the Palace Museum in the Forbidden City and the National Museum of China , other major museums include the National Art
Museum of China , the Capital Museum , the Beijing Art Museum , the Military Museum of the Chinese People 's Revolution , the Geological Museum of China , the
Beijing Museum of Natural History and the Paleozoological Museum of China .
</item 13>

<item 14>
List of national animals
Archived from the original on 2013 - 07 - 30 . Retrieved 2013 - 08 - 29 . Jump up ^ Minahan , James ( 2009 ) . The Complete Guide to National Symbols and
Emblems : Volume 2 . Greenwood Press . p. 908 . ISBN 0313345007 . ^ Jump up to : `` South Africa 's national symbols '' . SouthAfrica.info . Brand South Africa
. Archived from the original on 14 December 2011 . Retrieved 9 February 2012 . ^ Jump up to : `` South Korean Symbols '' . worldatlas . Retrieved 12 April 2016
. Jump up ^ `` Sri Lanka National Bird '' . Government of Sri Lanka Official Web Portal . Archived from the original on 14 March 2012 . Jump up ^ `` National
Symbols : National Animal '' . tanzania.go.tz . Tanzania Government Portal . Retrieved 14 January 2015 .
</item 14>

<item 15>
List of national animals
Danphe ( national bird ) Lophophorus impejanus Netherlands Lion ( heraldic symbol ) Panthera leo Black - tailed godwit ( national bird ) Limosa limosa New
Zealand Kiwi Apteryx sp . North Korea Chollima Mythical Norway Lion ( royal national animal ) Panthera leo White - throated dipper ( national bird ) Cinclus
cinclus Fjord horse ( national horse ) Equus ferus caballus Oman Arabian oryx ( national animal ) Oryx leucoryx Pakistan Markhor ( National animal ) Capra
falconeri Indus river dolphin ( National aquatic mammal ) Platanista indicus minor minor Chukar ( National bird ) Alectoris chukar Indus crocodile ( National
reptile ) Crocodylus palustris Shaheen falcon ( Heritage bird ) Falco peregrinus peregrinator Snow leopard ( National predator ) Panthera uncia Panama Harpy
eagle Harpia harpyja Papua New Guinea Dugong ( national marine mammal ) Dugong dugon Peru Vicuña ( national animal ) Vicugna vicugna Philippines Carabao (
national animal ) Bubalus bubalis Philippine
</item 15>

<item 16>
List of national animals
versicolor Carp ( national fish ) Cyprinus carpio Latvia White wagtail ( national bird ) Motacilla alba Two - spotted ladybird ( national insect ) Adalia
bipunctata Lithuania White stork Ciconia ciconia Macedonia Lion ( in Macedonian heraldry ) Panthera leo Madagascar Zebu ( in Malagasy heraldry ) Bos primigenius
indicus Ring - tailed lemur ( national animal ) Lemur catta Malaysia Malayan tiger ( national animal ) Panthera tigris jacksoni Malta Pharaoh Hound ( national
animal ) Canis lupus familiaris ( 1 ) Moldova Aurochs ( national animal ) Bos primigenius Mauritius Dodo Raphus cucullatus Mexico Golden eagle ( national animal
) Aquila chrysaetos Xoloitzcuintli ( national dog ) Canis lupus familiaris Jaguar ( national mammal ) Panthera onca Grasshopper ( national arthropod )
Sphenarium purpurascens Vaquita ( national marine mammal ) Phocoena sinus Nepal Cow ( national animal ) Bos taurus indicus Danphe ( national bird ) Lophophorus
impejanus Netherlands Lion ( heraldic symbol
</item 16>

<item 17>
List of national animals
virginianus West Indian manatee ( national aquatic animal ) Trichechus manatus Croatia Pine marten Martes martes Cuba Cuban trogon Priotelus temnurus Cyprus
Cypriot mouflon Ovis orientalis Czech Republic Double - tailed lion Mythical Denmark Mute swan ( national bird ) Cygnus olor Small tortoiseshell ( national
butterfly ) Aglais urticae Egypt Steppe eagle Aquila nipalensis Estonia Barn swallow ( national bird ) Hirundo rustica Eritrea Arabian camel Camelus dromedarius
Ethiopia Lion Panthera leo Faroe Islands Eurasian oystercatcher ( national bird ) Haematopus ostralgus Finland Brown bear ( national animal ) Ursus arctos
Whooper swan ( national bird ) Cygnus cygnus Holly blue ( national butterfly ) Celastrina argiolus European perch ( national fish ) Perca fluviatilis Seven -
spot ladybird ( national insect ) Coccinella septempunctata France Gallic rooster Gallus gallus domesticus Germany Unspecified Eagle Members of Accipitridae
Greece Phoenix Mythical Dolphins Delphinus Guatemala Quetzal Pharomachrus mocinno
</item 17>

<item 18>
List of national animals
bird ) Gallus lafayettii Tanzania Giraffe Giraffa camelopardalis Thailand Elephant Elephas maximus United Arab Emirates Arabian oryx ( national animal ) Oryx
leucoryx Peregrine falcon ( national bird ) Falco peregrinus United Kingdom Lion ( United Kingdom , England , Scotland , Wales ) Panthera leo Bulldog ( Britain
as `` British Bulldog '' ) Canis lupus familiaris Red kite ( Wales ) Milvus milvus Unicorn ( Scotland ) Mythical Y Ddraig Goch ( Welsh Dragon Wales ) Mythical
United States Bald eagle ( national bird ) Haliaeetus leucocephalus American bison ( national mammal ) Bison bison See also Animals portal Lists portal State
animal List of national birds Animals as heraldic charges Floral emblem National personification References Jump up ^ `` The Fennec Fox : Algeria 's National
Animal '' . algeria.com . Retrieved 2013 - 03 - 21 . Jump up ^ `` THE NATIONAL BIRD OF ANGOLA '' . BIRDS ANGOLA . Retrieved 12 April 2016 .
</item 18>

<item 19>
List of national animals
emufacts.com . Archived from the original on 2013 - 09 - 07 . Jump up ^ `` National Animal Of Austria '' . Retrieved 2018 - 01 - 02 . Jump up ^ Emily Wither (
11 November 2011 ) . `` Azerbaijan fights to protect horse from extinction '' . CNN . ^ Jump up to : `` NATIONAL SYMBOLS '' . Bangladesh Tourism Board .
Bangladesh : Ministry of Civil Aviation & Tourism . ^ Jump up to : `` 6 Extremely Rare National Animals '' . mentalfloss.com . Retrieved 2014 - 10 - 03 . Jump
up ^ `` Heraldic emblem and motto - About Belgium - Portal Belgian Government '' . www.belgium.be . Retrieved 2015 - 11 - 29 . Jump up ^ Stallings , Douglas (
2006 ) . Fodor 's Caribbean Ports of Call 2007 . New York : Random House . p. 204 . ISBN 1 - 4000 - 1698 - 3 . Retrieved 25 June 2011 .
</item 19>

<item 20>
Prime Minister of Australia
Belarus Belgium Belize Bermuda Bhutan Bosnia and Herzegovina Brazil Bulgaria Burkina Faso Cambodia Cameroon Canada Cape Verde Central African Republic Chad
Congo ( Kinshasa ) Cook Islands Croatia Cuba Curaçao Northern Cyprus Czech Republic Denmark Djibouti Dominica East Timor Egypt Equatorial Guinea Estonia Faroe
Islands Fiji Finland France Ghana Georgia Greece Greenland Grenada Guinea Guyana Haiti Hungary Iceland India Indonesia Iran Iraq Ireland Israel Italy Jamaica
Japan Jordan Kazakhstan Kenya North Korea South Korea Kosovo Kuwait Kyrgyzstan Laos Latvia Lebanon Lithuania Luxembourg Macedonia Malaysia Malta Mauritius
Moldova Mongolia Montenegro Morocco Myanmar ( Burma ) Nagorno - Karabakh Namibia Nepal Netherlands New Zealand Niue Norway Pakistan Papua New Guinea Peru
Philippines Poland Portugal Qatar Romania Russia Rwanda Saint Kitts and Nevis Saint Lucia Saint Vincent and the Grenadines Samoa São Tomé and Principe Saudi
Arabia Senegal Serbia Seychelles Singapore Sint Maarten Slovakia Slovenia Solomon Islands Somalia South Africa South Ossetia Spain Sri Lanka Sudan Swaziland
Sweden Syria Taiwan ( Republic of China ) Tajikistan Tanzania Thailand Tonga Trinidad and Tobago Tunisia Turkmenistan Turkey Turks and Caicos Islands Tuvalu
Uganda Ukraine United Arab Emirates United Kingdom Uzbekistan Vanuatu Vietnam Yemen Western Sahara Zambia Zimbabwe Retrieved from
</item 20>
=== END ITEM id=982b91df59545cc8 ===

=== ITEM id=fdc4bbae5b0696d8 ===
Gold sentences and facts:
Sentence 0: St. Elizabeths Hospital opened in 1855 as the first federally operated psychiatric hospital in the United States.
  Fact 0.0: St. Elizabeths Hospital opened in 1855.
  Fact 0.1: St. Elizabeths Hospital opened as the first federally operated psychiatric hospital in the United States.
Sentence 1:  Founded in 1861, it is the longest continuously operating hospital in the District.
  Fact 1.0: St. Elizabeths Hospital was founded in 1861.
  Fact 1.1: St. Elizabeths Hospital is the longest continuously operating hospital in the District.

Retrieved items:
<item 1>
Ware's Department Store
from 1899 to 1916, and an active member of St. John’s Methodist Episcopal Church.

 He retired from his active business in 1932.
</item 1>

<item 2>
Arnold Mills Historic District
Arnold Mills Historic District is a historic district encompassing a modest 19th-century mill village in eastern Cumberland, Rhode Island.

 The district lies along the Nate Whipple Highway (Rhode Island Route 120) and Sneech Pond Road, south of the Arnold Mills Reservoir.

 Sneech Pond Road was formerly the major east-west highway through the area prior to the construction of the Nate Whipple Highway in the 1960s.

 The Arnold Mills village is in part bisected by Abbott Run, the stream which serves as the outlet of the reservoir; Sneech Pond Road crosses the run on an
early 20th-century steel Pratt pony truss, now closed to vehicular traffic.

 The houses along this road generally date from the late 18th to mid-19th century, and mainly reflect Federal and Greek Revival styling.

 The most prominent structure in the district is the Arnold Mills United Methodist Church, located at the western end of the district on Nate Whipple Highway;
it was built 1825-27 and remodeled in 1846.
</item 2>

<item 3>
Providence Hospital (Washington, D.C.)
Providence Hospital is a 408 bed hospital located in the District of Columbia.

 Founded in 1861, it is the longest continuously operating hospital in the District.

 Providence Hospital is a member of Ascension Health, the largest non-profit health care organization in the United States.
</item 3>

<item 4>
The entries cover British and Australian church heritage. London’s St Paul’s, founded on the site of a church dating to 604, is Wren’s Grade I-listed Baroque
cathedral, rebuilt after the Great Fire. Rockhampton’s St Paul’s Cathedral (1883–1953) and adjacent hall (built circa 1900) are Queensland-listed. Augustine
became Canterbury’s first archbishop in 597. Other cathedrals include medieval Lichfield (England’s only
</item 4>

<item 5>
Heritage Hospital
Heritage Hospital is a hospital located in Tarboro, North Carolina.

 It is a part of the University Health Systems of Eastern Carolina (UHSEC).

 Edgecombe General Hospital opened as a county-owned hospital in 1916.

 It succeeded Pittman Hospital, which opened in 1901.

 In 1959, the Hill-Burton Act helped combine Edgecombe General Hospital, with three other facilities.

 Edgecombe County sold the hospital to Hospital Corporation of America (HCA) in 1982.

 HCA opened a 127-bed facility in 1985, named Heritage Hospital.

 UHSEC bought Heritage Hospital in 1998 from HCA.

 The hospitals focus is as a community hospital.

 The hospital has 101 general and 16 rehabilitation hospital beds.

 It has five Shared Inpatient/Ambulatory Surgery, two Endoscopy, and one C-Section operating rooms.
</item 5>

<item 6>
St. John's Regional Medical Center (California)
St. John's Regional Medical Center is a hospital located in Oxnard, California in the United States, and is operated by Dignity Health, along with its sister
hospital, St. John's Pleasant Valley Hospital in Camarillo, California.

 The hospital was founded in 1912.

 St. John's Regional Medical Center and St. John's Pleasant Valley Hospital offer comprehensive medical services, including 24-hour emergency medical and
surgical services and care, cancer and oncology care and support, cardiovascular care, community outreach and screenings, diagnostic imaging services,
laboratory services, maternity and women's services, neonatal intensive care, palliative care, patient and family education, rehabilitation services, spine and
orthopedic care, weight loss surgery, wound healing and oxygen therapy, and more.

 Together, St. John's Regional Medical Center and St. John's Pleasant Valley Hospital represent the largest acute-care health organization in Ventura County.

 St. John's hospitals serve all of Ventura County and beyond, including the cities of Camarillo, Moorpark, Oxnard, Port Hueneme, Ventura, and Somis.
</item 6>

<item 7>
Churches and related institutions: Karlsøy’s 1854 wooden church seats 570 and holds occasional services; Manhattan’s Jesuit St. Ignatius parish began in 1851
and was renamed in 1898. Istanbul’s Spring monastery is an ancient Orthodox pilgrimage shrine with an 1835 church; Hagia Irene is an Orthodox museum and concert
hall. Ballston Spa’s St. Mary’s is the Albany Diocese’s fourth-oldest parish; Iowa City’s church and rect
</item 7>

<item 8>
Westminster St Margaret and St John
St Margaret was an ancient parish in the City and Liberty of Westminster and the county of Middlesex.

 It included the core of modern Westminster, including the Palace of Westminster and the area around, but not including Westminster Abbey.

 In 1727 it was divided into St Margaret's and St John's, to coincide with the building of the Church of St John the Evangelist, constructed by the Commission
for Building Fifty New Churches in Smith Square to meet the demands of the growing population, but there continued to be a single vestry for the parishes of St
Margaret and St John.

 This was reformed in 1855 by the Metropolis Management Act, and the two parishes formed the Westminster District until 1887.

 In 1889 St Margaret and St John became part of the County of London.

 The vestry was abolished in 1900, to be replaced by Westminster City Council, but St Margaret and St John continued to have a nominal existence until 1922.
</item 8>

<item 9>
Montefiore New Rochelle Hospital
Montefiore New Rochelle Hospital (formerly Sound Shore Medical Center) is a community-based, teaching hospital located at 16 Guion Place in the city of New
Rochelle, in Westchester County, New York, and affiliated with the Albert Einstein College of Medicine.

 The hospital opened in 1892 as New Rochelle Hospital.

 On November 6, 2013, Sound Shore was acquired by the Bronx-based Montefiore Medical Center, the University Hospital for the Albert Einstein College of
Medicine, was renamed Montefiore New Rochelle Hospital, and became part of the Montefiore Health System.
</item 9>

<item 10>
Douglass (Washington, D.C.)
Douglass is a residential neighborhood in Southeast Washington, D.C., on the eastern side of St. Elizabeths Hospital, on the border of the Congress Heights
Metro Station.

 It is bounded by Suitland Parkway to the north and east, Alabama Avenue to the south, and the St. Elizabeths campus to the west.
</item 10>

<item 11>
St. Elizabeths Hospital
St. Elizabeths Hospital opened in 1855 as the first federally operated psychiatric hospital in the United States.

 Housing over 8,000 patients at its peak in the 1950s, the hospital at one point had a fully functioning medical-surgical unit, a school of nursing, and
accredited internships and psychiatric residencies.

 Its campus was designated a National Historic Landmark in 1990.
</item 11>

<item 12>
Vassar Brothers Medical Center
In 2002 Vassar Brothers Hospital officially became Vassar Brothers Medical Center.

 In September 2016, VBMC announced a new $500 million expansion which would almost double the number of available rooms.

 Construction on the expansion is expected to be completed in 2019.
</item 12>

<item 13>
St Mary de Lode Church, Gloucester
St Mary de Lode Church, Archdeacon Street, Gloucester GL1 2QT, is a Church of England church immediately outside the grounds of Gloucester Cathedral.

 It is believed by some to be on the site of the first Christian church in Britain.

 The church is in the Diocese of Gloucester and Grade I listed by English Heritage.

 It has also been known as "St. Mary Before the Gate of St. Peter", "St. Mary Broad Gate" and "St. Mary De Port".
</item 13>

<item 14>
Elizabeth City Regional Airport
Elizabeth City Regional Airport (IATA: ECG, ICAO: KECG, FAA LID: ECG) is a joint civil-military public and military use airport located three nautical miles
(6 km) southeast of the central business district of Elizabeth City, in Pasquotank County, North Carolina, United States.

 The airport, on the shore of the Pasquotank River, is also known as Elizabeth City-Pasquotank County Regional Airport or ECG Regional Airport.

 It is included in the National Plan of Integrated Airport Systems for 2011–2015, which categorized it as a "general aviation" facility.
</item 14>

<item 15>
Old Church of St George, Hill Street Dublin
The Old Church of St. George, commonly called "Little George's" in Hill Street (formerly Temple Street Lower) Parish of St. Mary, Dublin was built in 1668 by
the Eccles family for their workmen and also as a chapel-of-ease to the nearby St. Mary's Church.

 However, that St. Mary's Church was not St. Mary's Church, Dublin as its foundation stone was laid in 1700, and it was not St. Mary's Abbey, Dublin as it was
dissolved in 1539.

 Therefore St George's church, Hill Street, may have been a Chapel-of-Ease to St. Michan's Church in Church Street.

 The main body of the church, with the exception of the tower, was demolished in 1894.
</item 15>

<item 16>
Queen Elizabeth-class aircraft carrier
The "Queen Elizabeth" class is a class of two aircraft carriers of the United Kingdom's Royal Navy.

 The first,  , was named on 4 July 2014, with her ship commissioning planned for 2017, and an initial operating capability expected in 2018.

 The second, HMS "Prince of Wales" , is scheduled to be launched around Summer 2017, followed by commissioning in 2020 and service thereafter.

 On 5 September 2014, at the NATO 2014 Wales summit, the Prime Minister David Cameron announced that the second carrier would be brought into service, ending
years of uncertainty surrounding its future.

 This was confirmed by the November 2015 Government Strategic Defence Review, with both carriers entering service, one being available at any time.
</item 16>

<item 17>
History of psychiatric hospitals in Pittsburgh
Pittsburgh, Pennsylvania, United States, is home to a plethora of hospitals, be it for the physically ill or, what was defined as the insane and feeble minded.

 In 1891, the St. Margaret Memorial Hospital opened under John H. Shoenberger.

 In 1908, the Pittsburgh Hospital was run under C. A. Fagan, and on June 1, 1889, the South Side Hospital opened under Anna M. Rindlaub.

 Pittsburgh, commonly known as the "Steel City," also built up a reputation for its abundance of hospitals that had opened up within a fairly close time period
of each other.

 During this time, many new mental hospitals were established due to overcrowding.

 In 1899, a building to house the mentally insane, Mayview State Hospital, was constructed; but it was not long before the complex had a reputation “as a place
of sorrow” due to the lack of proper health care patients received during their stay.
</item 17>

<item 18>
Province of New Jersey
The Province of New Jersey was one of the Middle Colonies of Colonial America and became the U.S. state of New Jersey in 1776.

 The province had originally been settled by Europeans as part of New Netherland, but came under English rule after the surrender of Fort Amsterdam in 1664,
becoming a proprietary colony.

 The English then renamed the province after the Isle of Jersey in the English Channel.

 The Dutch Republic reasserted control for a brief period in 1673–1674.

 After that it consisted of two political divisions, East Jersey and West Jersey, until they were united as a royal colony in 1702.

 The original boundaries of the province were slightly larger than the current state, extending into a part of the present state of New York, until the border
was finalized in 1773.
</item 18>

<item 19>
Winfred Overholser
Winfred Overholser (1892 – October 6, 1964) was an American psychiatrist, president of the American Psychiatric Association, and for 25 years the superintendent
of St. Elizabeths Hospital, a federal institution for the mentally ill in Washington, D.C.
</item 19>

<item 20>
Vassar Brothers Medical Center
Vassar Brother Medical Center (locally known as Vassar Hospital or VBMC) is a major medical facility located in the city of Poughkeepsie, New York that is a
member of the Health Quest network, a nonprofit family of hospitals and healthcare centers in the Hudson Valley area.

 VBMC is one of two major medical centers located in Dutchess County, New York, the other being Mid-Hudson Regional Hospital of Westchester Medical Center.

 The hospital was first incorporated in 1882 under the name Vassar Brothers Hospital, following contributions made by John Guy Vassar following the death of his
brother.

 The hospital opened its doors in 1887, and initially had 40 beds divided up into four wards, each containing ten beds.

 At the time the hospital opened it also contained a labor and delivery ward, a children's ward, a nursery, three private rooms, and two isolation rooms.

 Several major renovations occurred in 1983, 1991, and 2001; adding critical care areas, a new operating and delivery wing, and a cancer care center,
respectively.
</item 20>
=== END ITEM id=fdc4bbae5b0696d8 ===
