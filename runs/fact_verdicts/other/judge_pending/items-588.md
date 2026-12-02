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

=== ITEM id=4a9f6a54dc3eb83e ===
Gold sentences and facts:
Sentence 0: The right-most label conveys the top - level domain ; for example , the domain name www.example.com belongs to the top - level domain com . The hierarchy of domains descends from the right to the left label in the name ; each label to the left specifies a subdivision , or subdomain of the domain to the right . For example : the label example specifies a node example.com as a subdomain of the com domain , and www is a label to create www.example.com , a subdomain of example.com . Each label may contain from 1 to 63 octets . The empty label is reserved for the root node and when fully qualified is expressed as the empty label terminated by a dot . The full domain name may not exceed a total length of 253 ASCII characters in its textual representation . Thus , when using a single character per label , the limit is 127 levels : 127 characters plus 126 dots have a total length of 253 . In practice , some domain registries may have shorter limits . A hostname is a domain name that has at least one associated IP address . For example , the domain names www.example.com and example.com are also hostnames , whereas the com domain is not . However , other top - level domains , particularly country code top - level domains , may indeed have an IP address , and if so , they are also hostnames . Hostnames impose restrictions on the characters allowed in the corresponding domain name . A valid hostname is also a valid domain name , but a valid domain name may not necessarily be valid as a hostname .
  Fact 0.0: The right-most label of a domain name conveys the top-level domain.
  Fact 0.1: In www.example.com, the top-level domain is com.
  Fact 0.2: The hierarchy of domains descends from the right label to the left label in the name.
  Fact 0.3: Each label to the left specifies a subdivision, or subdomain, of the domain to its right.
  Fact 0.4: The label example specifies the node example.com as a subdomain of the com domain.
  Fact 0.5: The label www creates www.example.com, a subdomain of example.com.
  Fact 0.6: Each label may contain from 1 to 63 octets.
  Fact 0.7: The empty label is reserved for the root node.
  Fact 0.8: When fully qualified, the root node is expressed as the empty label terminated by a dot.
  Fact 0.9: The full domain name may not exceed a total length of 253 ASCII characters in its textual representation.
  Fact 0.10: When using a single character per label, the limit is 127 levels.
  Fact 0.11: 127 characters plus 126 dots have a total length of 253.
  Fact 0.12: In practice, some domain registries may have shorter limits.
  Fact 0.13: A hostname is a domain name that has at least one associated IP address.
  Fact 0.14: The domain names www.example.com and example.com are also hostnames.
  Fact 0.15: The com domain is not a hostname.
  Fact 0.16: Other top-level domains, particularly country code top-level domains, may have an IP address.
  Fact 0.17: If another top-level domain has an IP address, it is also a hostname.
  Fact 0.18: Hostnames impose restrictions on the characters allowed in the corresponding domain name.
  Fact 0.19: A valid hostname is also a valid domain name.
  Fact 0.20: A valid domain name may not necessarily be valid as a hostname.

Retrieved items:
<item 1>
The DNS is a hierarchical tree of domain names, divided into zones served by name servers and rooted at the DNS root. ICANN oversees the domain-name system and
authorizes registrars, which manage public registrations. Top-level domains include generic domains (such as .com, .net, .edu, and .org) and country-code
domains; second- and third-level names are commonly available to end users. Names consist of dot-separated labels, read from right to left: the rightmost label
is
</item 1>

<item 2>
Domain name
Domain name - wikipedia Domain name Jump to : navigation , search This article is about domain names in the Internet . For other uses , see Domain . The
hierarchy of labels in a fully qualified domain name . A domain name is an identification string that defines a realm of administrative autonomy , authority or
control within the Internet . Domain names are formed by the rules and procedures of the Domain Name System ( DNS ) . Any name registered in the DNS is a domain
name . Domain names are used in various networking contexts and for application - specific naming and addressing purposes . In general , a domain name
represents an Internet Protocol ( IP ) resource , such as a personal computer used to access the Internet , a server computer hosting a web site , or the web
site itself or any other service communicated via the Internet . In 2017 , 330.6 million domain names had been registered . Domain names are organized in
subordinate levels ( subdomains ) of the DNS root domain , which is nameless .
</item 2>

<item 3>
Domain name
Use in web site hosting The domain name is a component of a uniform resource locator ( URL ) used to access web sites , for example : URL :
http://www.example.net/index.html Top - level domain : net Second - level domain : example Host name : www A domain name may point to multiple IP addresses to
provide server redundancy for the services offered , a feature that is used to manage the traffic of large , popular web sites . Web hosting services , on the
other hand , run servers that are typically assigned only one or a few addresses while serving websites for many domains , a technique referred to as virtual
web hosting . Such IP address overloading requires that each request identifies the domain name being referenced , for instance by using the HTTP request header
field Host : , or Server Name Indication . Abuse and regulation Critics often claim abuse of administrative power over domain names . Particularly noteworthy
was the VeriSign Site Finder system which redirected all unregistered . com and . net domains to a VeriSign webpage .
</item 3>

<item 4>
Hostnames follow stricter character rules than domain names: every valid hostname is a valid domain name, but not vice versa. Domain names end in a top-level
domain (TLD), such as .com, .net, or .org. The original TLD system included country-code domains and seven generic domains: .gov, .edu, .com, .mil, .org, .net,
and .int; more generic TLDs were later added. DNS labels are separated by dots.
</item 4>

<item 5>
Domain name
Contents ( hide ) 1 Purpose 2 History 3 Domain name space 3.1 Domain name syntax 3.2 Top - level domains 3.3 Second - level and lower level domains 3.4
Internationalized domain names 4 Domain name registration 4.1 History 4.2 Administration 4.3 Technical requirements and process 4.4 Business models 5 Resale of
domain names 6 Domain name confusion 7 Use in web site hosting 8 Abuse and regulation 8.1 Truth in Domain Names Act 8.2 Seizures 8.3 Suspensions 9 Fictitious
domain name 10 See also 11 References 12 External links Purpose Domain names serve to identify Internet resources , such as computers , networks , and services
, with a text - based label that is easier to memorize than the numerical addresses used in the Internet protocols . A domain name may represent entire
collections of such resources or individual instances . Individual Internet host computers use domain names as host identifiers , also called host names . The
term host name is also used for the leaf labels in the domain name system , usually without further subordinate domain name space .
</item 5>

<item 6>
Domain names are memorable, dot-separated DNS identifiers that map Internet resources to IP addresses. Their hierarchical labels run from TLDs through
second-level names and subdomains; hostnames have stricter rules. Domains support mobility, redundancy, and virtual hosting. ICANN coordinates DNS and accredits
registrars; registries maintain records, while registrants receive time-limited use—not ownership—and manage administrative, technical, and billing contacts.
TLDs include generic, country-code, special-use, and newer branded
</item 6>

<item 7>
Domain name
Domain name space Today , the Internet Corporation for Assigned Names and Numbers ( ICANN ) manages the top - level development and architecture of the Internet
domain name space . It authorizes domain name registrars , through which domain names may be registered and reassigned . The hierarchical domain name system ,
organized into zones , each served by domain name servers . The domain name space consists of a tree of domain names . Each node in the tree holds information
associated with the domain name . The tree sub-divides into zones beginning at the DNS root zone . Domain name syntax A domain name consists of one or more
parts , technically called labels , that are conventionally concatenated , and delimited by dots , such as example.com . The right-most label conveys the top -
level domain ; for example , the domain name www.example.com belongs to the top - level domain com . The hierarchy of domains descends from the right to the
left label in the name ; each label to the left specifies a subdivision , or subdomain of the domain to the right .
</item 7>

<item 8>
Domain name
Host names appear as a component in Uniform Resource Locators ( URLs ) for Internet resources such as web sites ( e.g. , en.wikipedia.org ) . Domain names are
also used as simple identification labels to indicate ownership or control of a resource . Such examples are the realm identifiers used in the Session
Initiation Protocol ( SIP ) , the Domain Keys used to verify DNS domains in e-mail systems , and in many other Uniform Resource Identifiers ( URIs ) . An
important function of domain names is to provide easily recognizable and memorizable names to numerically addressed Internet resources . This abstraction allows
any resource to be moved to a different physical location in the address topology of the network , globally or locally in an intranet . Such a move usually
requires changing the IP address of a resource and the corresponding translation of this IP address to and from its domain name . Domain names are used to
establish a unique identity . Organizations can choose a domain name that corresponds to their name , helping Internet users to reach them easily . A generic
domain is a name that defines a general category , rather than a specific or personal instance , for example , the name of an industry , rather than a company
name .
</item 8>

<item 9>
A domain name is an identification string governed by the Domain Name System (DNS), defining an area of administrative authority or control on the Internet. It
can identify IP-based resources such as computers, servers, websites, or online services. Domain names form a hierarchy of subordinate levels, or subdomains,
beneath the nameless DNS root. In 2017, 330.6 million domain names were registered.
</item 9>

<item 10>
Domain names are memorable text labels used to identify Internet resources—such as computers, networks, and services—instead of numerical protocol addresses. A
name can refer to a collection of resources or an individual instance. On a host computer, it serves as a host identifier or hostname; the term also refers to
leaf labels in the domain name system that have no subordinate domain space.
</item 10>

<item 11>
Domain name
For special purposes , such as network testing , documentation , and other applications , IANA also reserves a set of special - use domain names . This list
contains domain names such as example , local , localhost , and test . Other top - level domain names containing trade marks are registered for corporate use .
Cases include brands such as BMW , Google , and Canon . Second - level and lower level domains Below the top - level domains in the domain name hierarchy are
the second - level domain ( SLD ) names . These are the names directly to the left of . com , . net , and the other top - level domains . As an example , in the
domain example.co.uk , co is the second - level domain . Next are third - level domains , which are written immediately to the left of a second - level domain .
There can be fourth - and fifth - level domains , and so on , with virtually no limitation . An example of an operational domain name with four levels of domain
labels is sos.state.oh.us . Each label is separated by a full stop ( dot ) . '
</item 11>

<item 12>
Domain name
Some examples of generic names are books.com , music.com , and travel.info . Companies have created brands based on generic names , and such generic domain
names may be valuable . Domain names are often simply referred to as domains and domain name registrants are frequently referred to as domain owners , although
domain name registration with a registrar does not confer any legal ownership of the domain name , only an exclusive right of use for a particular duration of
time . The use of domain names in commerce may subject them to trademark law . History The practice of using a simple memorable abstraction of a host 's
numerical address on a computer network dates back to the ARPANET era , before the advent of today 's commercial Internet . In the early network , each computer
on the network retrieved the hosts file ( host. txt ) from a computer at SRI ( now SRI International ) , which mapped computer host names to numerical addresses
. The rapid growth of the network made it impossible to maintain a centrally organized hostname registry and in 1983 the Domain Name System was introduced on
the ARPANET and published by the Internet Engineering Task Force as RFC 882 and RFC 883 .
</item 12>

<item 13>
Domain name
Labels are always separated by the full stop ( period ) character in the textual name representation . Business models Domain names are often seen in analogy to
real estate in that domain names are foundations on which a website can be built , and the highest quality domain names , like sought - after real estate , tend
to carry significant value , usually due to their online brand - building potential , use in advertising , search engine optimization , and many other criteria
. A few companies have offered low - cost , below - cost or even free domain registration with a variety of models adopted to recoup the costs to the provider .
These usually require that domains be hosted on their website within a framework or portal that includes advertising wrapped around the domain holder 's content
, revenue from which allows the provider to recoup the costs . Domain registrations were free of charge when the DNS was new . A domain holder may provide
infinite number of subdomains in their domain . For example , the owner of example.org could provide subdomains such as foo.example.org and foo.bar.example.org
to interested parties . Many desirable domain names are already assigned and users must search for other acceptable names , using Web - based search features ,
or WHOIS and dig operating system tools .
</item 13>

<item 14>
Domain name
Below these levels , the next domain name component has been used to designate a particular host server . Therefore , ftp.example.com might be an FTP server ,
www.example.com would be a World Wide Web server , and mail.example.com could be an email server , each intended to perform only the implied function . Modern
technology allows multiple physical servers with either different ( cf . load balancing ) or even identical addresses ( cf . anycast ) to serve a single
hostname or domain name , or multiple domain names to be served by a single computer . The latter is very popular in Web hosting service centers , where service
providers host the websites of many organizations on just a few servers . The hierarchical DNS labels or components of domain names are separated in a fully
qualified name by the full stop ( dot , . ) . Internationalized domain names Main article : Internationalized domain name The character set allowed in the
Domain Name System is based on ASCII and does not allow the representation of names and words of many languages in their native scripts or alphabets . ICANN
approved the Internationalized domain name ( IDNA ) system , which maps Unicode strings used in application user interfaces into the valid DNS character set by
an encoding called Punycode .
</item 14>

<item 15>
Domain names consist of dot-separated labels (1–63 octets); fully qualified names end at the root, and textual names are limited to 253 characters (up to 127
single-character labels). A hostname is a domain with an associated IP address and may face extra character restrictions. Domains can be valuable branding
assets; some registrars offset low or free registration costs with advertising or hosting requirements. Owners can create unlimited subdomains, though desirable
names may already be taken, prompting searches via registrars
</item 15>

<item 16>
Domain name
Each label is separated by a full stop ( dot ) . ' sos ' is said to be a sub-domain of ' state.oh.us ' , and ' state ' a sub-domain of ' oh.us ' , etc . In
general , subdomains are domains subordinate to their parent domain . An example of very deep levels of subdomain ordering are the IPv6 reverse resolution DNS
zones , e.g. , 1.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.0.ip6.arpa , which is the reverse DNS resolution domain name for the IP address of
a loopback interface , or the localhost name . Second - level ( or lower - level , depending on the established parent hierarchy ) domain names are often
created based on the name of a company ( e.g. , bbc.co.uk ) , product or service ( e.g. hotmail.com ) . Below these levels , the next domain name component has
been used to designate a particular host server .
</item 16>

<item 17>
Domain names consist of labels separated by dots, with each label forming a subdomain of the one to its right (for example, “sos” is under “state.oh.us”). DNS
names can have very deep hierarchies, as in IPv6 reverse-lookup zones. Second-level domains often identify a company, product, or service, while further labels
may identify a particular host server.
</item 17>

<item 18>
Domain name
Hostnames impose restrictions on the characters allowed in the corresponding domain name . A valid hostname is also a valid domain name , but a valid domain
name may not necessarily be valid as a hostname . Top - level domains The top - level domains ( TLDs ) such as com , net and org are the highest level of domain
names of the Internet . Top - level domains form the DNS root zone of the hierarchical Domain Name System . Every domain name ends with a top - level domain
label . When the Domain Name System was devised in the 1980s , the domain name space was divided into two main groups of domains . The country code top - level
domains ( ccTLD ) were primarily based on the two - character territory codes of ISO - 3166 country abbreviations . In addition , a group of seven generic top -
level domains ( gTLD ) was implemented which represented a set of categories of names and multi-organizations . These were the domains gov , edu , com , mil ,
org , net , and int . During the growth of the Internet , it became desirable to create additional generic top - level domains .
</item 18>

<item 19>
Domain name
The first - level set of domain names are the top - level domains ( TLDs ) , including the generic top - level domains ( gTLDs ) , such as the prominent domains
com , info , net , edu , and org , and the country code top - level domains ( ccTLDs ) . Below these top - level domains in the DNS hierarchy are the second -
level and third - level domain names that are typically open for reservation by end - users who wish to connect local area networks to the Internet , create
other publicly accessible Internet resources or run web sites . The registration of these domain names is usually administered by domain name registrars who
sell their services to the public . A fully qualified domain name ( FQDN ) is a domain name that is completely specified with all labels in the hierarchy of the
DNS , having no parts omitted . Labels in the Domain Name System are case - insensitive , and may therefore be written in any desired capitalization method ,
but most commonly domain names are written in lowercase in technical contexts .
</item 19>

<item 20>
Domain names provide memorable identifiers for Internet resources, map names to IP addresses, and allow resources to move by updating that mapping. They can
identify organizations or generic categories and appear in URLs (e.g., www.example.net: host www, second-level domain example, top-level domain net). Domains
may map to multiple IPs for redundancy, while virtual hosting serves many domains from few IPs using HTTP Host headers or SNI. A cited regulatory controversy
was VeriSign’s Site Finder, which redirected unregistered
</item 20>
=== END ITEM id=4a9f6a54dc3eb83e ===

=== ITEM id=7f6c1605ae0cb48a ===
Gold sentences and facts:
Sentence 0: Homer Jay Simpson is a fictional character and the main protagonist of the American animated television series "The Simpsons" as the patriarch of the eponymous family.
  Fact 0.0: Homer Jay Simpson is a fictional character.
  Fact 0.1: Homer Jay Simpson is the main protagonist of the American animated television series 'The Simpsons'.
  Fact 0.2: Homer Jay Simpson is the patriarch of the Simpson family, the family the show is named after.
Sentence 1:  He is voiced by Dan Castellaneta and first appeared on television, along with the rest of his family, in "The Tracey Ullman Show" short "Good Night" on April 19, 1987.
  Fact 1.0: Homer Simpson is voiced by Dan Castellaneta.
  Fact 1.1: Homer Simpson first appeared on television along with the rest of his family.
  Fact 1.2: Homer Simpson's first television appearance was in the short 'Good Night' from 'The Tracey Ullman Show'.
  Fact 1.3: Homer Simpson's first television appearance was on April 19, 1987.
Sentence 2: Daniel Louis Castellaneta ( ; born October 29, 1957) is an American actor, voice actor, comedian and screenwriter.
  Fact 2.0: Daniel Louis Castellaneta was born October 29, 1957.
  Fact 2.1: Daniel Louis Castellaneta is an American actor.
  Fact 2.2: Daniel Louis Castellaneta is a voice actor.
  Fact 2.3: Daniel Louis Castellaneta is a comedian.
  Fact 2.4: Daniel Louis Castellaneta is a screenwriter.

Retrieved items:
<item 1>
The Itchy &amp; Scratchy Show
(voiced by Alex Rocco, and, later, Hank Azaria), who runs the studio and produces the show.
</item 1>

<item 2>
Ned Flanders
Nedward "Ned" Flanders, Jr. is a recurring fictional character in the animated television series "The Simpsons".

 He is voiced by Harry Shearer, and first appeared in the series premiere episode "Simpsons Roasting on an Open Fire".

 He is the good-natured, cheery next-door neighbor to the Simpson family and is generally loathed by Homer Simpson.

 A devout Evangelical Christian with an annoyingly perfect family, he is among the friendliest and most compassionate of Springfield's residents and is
generally considered a pillar of the Springfield community.
</item 2>

<item 3>
Rodger Bumpass
Rodger Bumpass (born November 20, 1951) is an American actor and voice actor.

 He is best known for his long-running role as Squidward Tentacles on the American animated television series "SpongeBob SquarePants".

 He voices many other characters on the show, including Dr. Forrest and various anchovies.

 He also voiced The Chief in the animated series "Where on Earth Is Carmen Sandiego?

", and Mr. Besser, the school principal in the animated series "The Kids from Room 402".

 Bumpass has many other credits in animated films, animated television series, and video games.
</item 3>

<item 4>
The Simpsons (season 28)
The twenty-eighth season of the animated television series "The Simpsons" began airing on Fox in the United States on September 25, 2016, and ended on May 21,
2017.

 On May 4, 2015, Fox announced that "The Simpsons" had been renewed for season 28.
</item 4>

<item 5>
Citizen Joe
"Citizen Joe" is the fifteenth episode for season eight of the Canadian-American military science fiction television series "Stargate SG-1".

 The episode features known voice actor Dan Castellaneta, who voices Homer Simpson in "The Simpsons".

 The episode was written by executive producer Robert C. Cooper, the episode was directed by Andy Mikita.

 The episode received a below average Nielsen household rating and received no syndication rating to compare.

 The episode got strong reviews from major media publishers worldwide.
</item 5>

<item 6>
Girly Edition
"Girly Edition" is the twenty-first episode in the ninth season of the American animated television series "The Simpsons".

 It originally aired on the Fox network in the United States on April 19, 1998.

 In the episode, Lisa and Bart Simpson must co-anchor a new news program, though when Bart is seen as a more successful news anchor, Lisa becomes jealous and
seeks revenge.

 Meanwhile, in the subplot, Homer Simpson gets a monkey helper because of his laziness.

 "Girly Edition" was the first episode written by Larry Doyle and was directed by Mark Kirkland.

 Much of the subplot was inspired by the film "Monkey Shines".

 Critics gave the episode positive reviews and it was well received by Lisa's voice actress Yeardley Smith.
</item 6>

<item 7>
List of The Simpsons comics
The following is a list of comic book series based on the animated TV show The Simpsons and published by Bongo Comics in the United States.

 The first comic strips based on "The Simpsons" appeared in 1991 in the magazine "Simpsons Illustrated" (not to be confused with the comic publications from
2012 bearing the same name), which was a companion magazine to the show.

 The comic strips were popular and a one-shot comic book entitled "Simpsons Comics and Stories", containing three different stories, was released in 1993 for
the fans.

 The book was a success and due to this, the creator of "The Simpsons", Matt Groening, and his companions Bill Morrison, Mike Rote, Steve Vance and Cindy Vance
created the publishing company Bongo Comics.

 By the end of 1993, Bongo was publishing four titles: "Simpsons Comics", "Bartman", "Radioactive Man" and "Itchy & Scratchy Comics".
</item 7>

<item 8>
Mona Leaves-a
"Mona Leaves-a" is the nineteenth episode of "The Simpsons"<nowiki>'</nowiki> nineteenth season.

 It originally aired on the Fox network in the United States on May 11, 2008.

 The episode features the death of Homer's mother, Mona Simpson.

 Homer is reunited with his mother, Mona, but is not willing to forgive her for all the times she left him as a child.

 When she dies, a guilt-ridden Homer attempts to make it up to her by fulfilling her final wishes.

 It was written by Joel H. Cohen and directed by Mike B. Anderson and Ralph Sosa.

 Glenn Close makes her third appearance as Mona Simpson, and Lance Armstrong has a cameo as himself.
</item 8>

<item 9>
Moe Szyslak
Morris "Moe" Szyslak is a fictional character from the American animated television series "The Simpsons".

 He is voiced by Hank Azaria and first appeared in the series premiere episode "Simpsons Roasting on an Open Fire".

 Moe is the proprietor and bartender of Moe's Tavern, a Springfield bar frequented by Homer Simpson, Barney Gumble, Carl Carlson, Lenny Leonard, Sam, Larry, and
others.
</item 9>

<item 10>
Homer to the Max
"Homer to the Max" is the thirteenth episode of "The Simpsons"<nowiki>'</nowiki> tenth season.

 It originally aired on the Fox network in the United States on February 7, 1999.

 In the episode, Homer discovers that a new television show, "Police Cops", has a hero also named Homer Simpson.

 He is delighted with the positive attention he receives because of his name, but when the television character is rewritten from a hero to a bumbling idiot, he
is mocked and taunted, so he changes his name to "Max Power" to rid himself of the negative attention.

 Max gains new friends, and is forced into a protest to prevent a forest from being knocked down.

 In the end, he changes his name back to Homer Simpson.
</item 10>

<item 11>
Townsend Coleman
Townsend Putnam Coleman III (born May 28, 1954) is an American voice actor who performed in many animated series and TV commercials beginning in the early
1980s.

 Among his most notable roles are Michaelangelo from "Teenage Mutant Ninja Turtles", Wayne Gretzky on "ProStars" and the title character in "Where's Waldo?

" and the eponymous "The Tick" and he also did additional voices in "Dexter's Laboratory", "The Powerpuff Girls", "Adventure Time", "Animaniacs", "The Buzz on
Maggie", "Camp Lazlo", "CatDog", "Catscratch", "Danny Phantom", "Dave the Barbarian", "", "The Fairly OddParents", "Foster's Home for Imaginary Friends",
"Gravity Falls", "Hi Hi Puffy AmiYumi", "", "The Loud House", "The Mighty B!

", "My Life As A Teenage Robot" and "The Replacements" and he also did the voice of Knotty in "" (1992) and he also did additional voices in films "Fantasia
2000" (1999) and "Sing" (2016)
</item 11>

<item 12>
Dan Castellaneta
Daniel Louis Castellaneta ( ; born October 29, 1957) is an American actor, voice actor, comedian and screenwriter.

 Noted for his long-running role as Homer Simpson on the animated television series "The Simpsons", he also voices many other characters for the show, including
Abraham "Grampa" Simpson, Barney Gumble, Krusty the Clown, Sideshow Mel, Groundskeeper Willie, Mayor Quimby and Hans Moleman.
</item 12>

<item 13>
The Simpsons Theme
"The Simpsons" Theme", also referred to as "The Simpsons" Main Title Theme" in album releases, is the theme music of the animated television series "The
Simpsons".

 It plays during the opening sequence and was composed by Danny Elfman in 1989, after series creator Matt Groening approached him requesting a retro-style
theme.

 The piece, which took 3 days, 2 hours, 48 minutes, and 19 seconds to create, has been noted by Elfman as the most popular of his career.

 The theme, as used for the opening sequence, was re-arranged during season 2, and the current arrangement by Alf Clausen was introduced at the beginning of the
third season.
</item 13>

<item 14>
Mona Simpson (The Simpsons)
Mona Penelope Simpson (née Olsen) is a recurring fictional character in the animated television series "The Simpsons".

 She has been voiced by several actresses, including Maggie Roswell, Tress MacNeille, Pamela Hayden, and most prominently, Glenn Close.

 Glenn Close's performances as Mona have been well received by critics and she was named one of the top 25 guest stars on the show by IGN.
</item 14>

<item 15>
My Mother the Carjacker
"My Mother the Carjacker" is the second episode of "The Simpsons"<nowiki>'</nowiki> fifteenth season.

 It first aired on the Fox network in the United States on November 9, 2003.

 Homer receives a cryptic message in the newspaper informing him to come to a certain place at midnight, and soon discovers that the person who wrote the
message is his mother, Mona Simpson.

 It was written by Michael Price and directed by Nancy Kruse.

 Glenn Close makes her second of six guest spots as Homer's mother.

 It has a direct link from the season seven episode, "Mother Simpson".

 It was nominated for a Writers Guild of America Award in 2004.

 In its original run, the episode received 12.4 million viewers.
</item 15>

<item 16>
Homer Simpson
Homer Jay Simpson is a fictional character and the main protagonist of the American animated television series "The Simpsons" as the patriarch of the eponymous
family.

 He is voiced by Dan Castellaneta and first appeared on television, along with the rest of his family, in "The Tracey Ullman Show" short "Good Night" on April
19, 1987.

 Homer was created and designed by cartoonist Matt Groening while he was waiting in the lobby of James L. Brooks' office.

 Groening had been called to pitch a series of shorts based on his comic strip "Life in Hell" but instead decided to create a new set of characters.

 He named the character after his father, Homer Groening.

 After appearing for three seasons on "The Tracey Ullman Show", the Simpson family got their own series on Fox that debuted December 17, 1989.
</item 16>

<item 17>
Homer Simpson, This Is Your Wife
"Homer Simpson, This Is Your Wife" is the fifteenth episode of the seventeenth season of the American animated television sitcom "The Simpsons".

 It originally aired on the Fox network in the United States on March 26, 2006, and was watched by around ten million people during that broadcast.

 In the episode, Homer signs the Simpson family up for a reality show in which the mothers of two families switch places.

 Marge gets to live with a friendly man named Charles and his perfect son, while Homer, Bart, and Lisa must spend time with Charles' strict wife Verity.
</item 17>

<item 18>
Grampa Simpson
Abraham Jedediah Simpson II, often known as Grampa, is a fictional character in the animated television series "The Simpsons".

 He made his first appearance in the episode entitled "Grampa and the Kids", a Simpsons short on "The Tracey Ullman Show".

 Voiced by Dan Castellaneta, he is the father of Homer Simpson and the grandfather of Bart, Lisa and Maggie Simpson.

 In the 1000th issue of "Entertainment Weekly", Grampa was selected as the Grandpa for "The Perfect TV Family".
</item 18>

<item 19>
Good Night (The Simpsons short)
"Good Night" (also known as "Good Night Simpsons") is the first of forty-eight Simpsons shorts that appeared on the variety show "The Tracey Ullman Show".

 It originally aired on the Fox network in the United States on April 19, 1987, during the third episode of "The Tracey Ullman Show" and marks the first
appearance of the Simpson family — Homer, Marge, Bart, Lisa, and Maggie — on television.

 After three seasons on Tracey Ullman, the shorts would be adapted into the animated show "The Simpsons".

 "Good Night" has since been aired on the show in the episode "The Simpsons 138th Episode Spectacular" (in its entirety), along with several other Ullman
shorts, and is one of the few shorts to ever be released on DVD, being included in the Season 1 DVD set.
</item 19>

<item 20>
The Itchy &amp; Scratchy Show
The Itchy & Scratchy Show (often shortened as Itchy & Scratchy) is a running gag and fictional animated television series featured in the American animated
television series "The Simpsons".

 It usually appears as a part of "The Krusty the Clown Show", watched regularly by Bart Simpson and Lisa Simpson.

 Itself an animated cartoon, "The Itchy & Scratchy Show" depicts a sadistic anthropomorphic blue mouse, Itchy (voiced by Dan Castellaneta), who repeatedly maims
and kills an anthropomorphic, hapless threadbare black cat, Scratchy (voiced by Harry Shearer).

 The cartoon first appeared in "The Tracey Ullman Show" short "The Bart Simpson Show", which originally aired November 20, 1988.

 The cartoon's first appearance in "The Simpsons" was in the 1990 episode "There's No Disgrace Like Home".

 Typically presented as 15-to-60-second-long cartoons, the show is filled with gratuitous violence.

 "The Simpsons" also occasionally features characters who are involved with the production of "The Itchy & Scratchy Show", including Roger Meyers Jr.
</item 20>
=== END ITEM id=7f6c1605ae0cb48a ===

=== ITEM id=49ff720ff8e9439e ===
Gold sentences and facts:
Sentence 0: Within the oral mucosa ( a mucous membrane ) lining the mouth and also on the tongue and palates and mouth floor , are the minor salivary glands ; their secretions are mainly mucous and are innervated by the facial nerve ( the seventh cranial nerve ) . The glands also secrete amylase a first stage in the breakdown of food acting on the carbohydrate in the food to transform the starch content into maltose . There are other glands on the surface of the tongue that encircle taste buds on the back part of the tongue and these also produce lingual lipase . Lipase is a digestive enzyme that catalyses the hydrolysis of lipids ( fats ) . These glands are termed Von Ebner 's glands which have also been shown to have another function in the secretion of histatins which offer an early defense ( outside of the immune system ) against microbes in food , when it makes contact with these glands on the tongue tissue . Sensory information can stimulate the secretion of saliva providing the necessary fluid for the tongue to work with and also to ease swallowing of the food .
  Fact 0.0: The minor salivary glands are within the oral mucosa, which is a mucous membrane lining the mouth.
  Fact 0.1: The minor salivary glands are also located on the tongue, the palates, and the mouth floor.
  Fact 0.2: The secretions of the minor salivary glands are mainly mucous.
  Fact 0.3: The minor salivary glands are innervated by the facial nerve.
  Fact 0.4: The facial nerve is the seventh cranial nerve.
  Fact 0.5: The minor salivary glands also secrete amylase.
  Fact 0.6: Amylase is a first stage in the breakdown of food.
  Fact 0.7: Amylase acts on the carbohydrate in food to transform the starch content into maltose.
  Fact 0.8: Other glands on the surface of the tongue encircle taste buds on the back part of the tongue.
  Fact 0.9: These tongue glands also produce lingual lipase.
  Fact 0.10: Lipase is a digestive enzyme.
  Fact 0.11: Lipase catalyses the hydrolysis of lipids (fats).
  Fact 0.12: The tongue glands that produce lingual lipase are termed Von Ebner's glands.
  Fact 0.13: Von Ebner's glands have also been shown to have another function in the secretion of histatins.
  Fact 0.14: Histatins offer an early defense against microbes in food, outside of the immune system.
  Fact 0.15: Histatins act against microbes in food when the food makes contact with the glands on the tongue tissue.
  Fact 0.16: Sensory information can stimulate the secretion of saliva.
  Fact 0.17: Saliva provides the necessary fluid for the tongue to work with.
  Fact 0.18: Saliva also eases swallowing of the food.

Retrieved items:
<item 1>
Human digestive system
This breaks down fats to some degree though is not as efficient as the pancreatic lipase . The pylorus , the lowest section of the stomach which attaches to the
duodenum via the pyloric canal , contains countless glands which secrete digestive enzymes including gastrin . After an hour or two , a thick semi-liquid called
chyme is produced . When the pyloric sphincter , or valve opens , chyme enters the duodenum where it mixes further with digestive enzymes from the pancreas ,
and then passes through the small intestine , where digestion continues . When the chyme is fully digested , it is absorbed into the blood . 95 % of absorption
of nutrients occurs in the small intestine . Water and minerals are reabsorbed back into the blood in the colon of the large intestine , where the environment
is slightly acidic . Some vitamins , such as biotin and vitamin K produced by bacteria in the gut flora of the colon are also absorbed . The parietal cells in
the fundus of the stomach , produce a glycoprotein called intrinsic factor which is essential for the absorption of vitamin B12 .
</item 1>

<item 2>
Small intestine
The parts of the intestine are as follows : Layer Duodenum Jejunum Ileum Serosa 1st part serosa , 2nd -- 4th adventitia Normal Normal Muscularis externa
Longitudinal and circular layers , with Auerbach 's ( myenteric ) plexus in between Same as duodenum Same as duodenum Submucosa Brunner 's glands and Meissner
's ( submucosal ) plexus No BG No BG Mucosa : muscularis mucosae Normal Normal Normal Mucosa : lamina propria No PP No PP Peyer 's patches Mucosa : intestinal
epithelium Simple columnar . Contains goblet cells , Paneth cells Similar to duodenum ? Development ( edit ) See also : Development of the digestive system The
small intestine develops from the midgut of the primitive gut tube . By the fifth week of embryological life , the ileum begins to grow longer at a very fast
rate , forming a U-shaped fold called the primary intestinal loop . The loop grows so fast in length that it outgrows the abdomen and protrudes through the
umbilicus .
</item 2>

<item 3>
Small intestine
This is because the cellulose is made out of beta - glucose , making the inter-monosaccharidal bindings different from the ones present in starch , which
consists of alpha - glucose . Humans lack the enzyme for splitting the beta - glucose - bonds , something reserved for herbivores and bacteria from the large
intestine . Absorption ( edit ) Digested food is now able to pass into the blood vessels in the wall of the intestine through either diffusion or active
transport . The small intestine is the site where most of the nutrients from ingested food are absorbed . The inner wall , or mucosa , of the small intestine is
lined with simple columnar epithelial tissue . Structurally , the mucosa is covered in wrinkles or folds called plicae circulares , which are considered
permanent features in the wall of the organ . They are distinct from rugae which are considered non-permanent or temporary allowing for distention and
contraction . From the plicae circulares project microscopic finger - like pieces of tissue called villi ( Latin for `` shaggy hair '' ) . The individual
epithelial cells also have finger - like projections known as microvilli .
</item 3>

<item 4>
Human digestive system
Chyle is then transported through the lymphatic system to the rest of the body . The suspensory muscle marks the end of the duodenum and the division between
the upper gastrointestinal tract and the lower GI tract . The digestive tract continues as the jejunum which continues as the ileum . The jejunum , the
midsection of the small intestine contains circular folds , flaps of doubled mucosal membrane which partially encircle and sometimes completely encircle the
lumen of the intestine . These folds together with villi serve to increase the surface area of the jejunum enabling an increased absorption of digested sugars ,
amino acids and fatty acids into the bloodstream . The circular folds also slow the passage of food giving more time for nutrients to be absorbed . The last
part of the small intestine is the ileum . This also contains villi and vitamin B12 ; bile acids and any residue nutrients are absorbed here . When the chyme is
exhausted of its nutrients the remaining waste material changes into the semi-solids called feces , which pass to the large intestine , where bacteria in the
gut flora further break down residual proteins and starches .
</item 4>

<item 5>
Small intestine
By week 10 , the loop retracts back into the abdomen . Between weeks six and ten the small intestine rotates anticlockwise , as viewed from the front of the
embryo . It rotates a further 180 degrees after it has moved back into the abdomen . This process creates the twisted shape of the large intestine . Function (
edit ) Food from the stomach is allowed into the duodenum through the pylorus by a muscle called the pyloric sphincter . Digestion ( edit ) The small intestine
is where most chemical digestion takes place . Many of the digestive enzymes that act in the small intestine are secreted by the pancreas and liver and enter
the small intestine via the pancreatic duct . Pancreatic enzymes and bile from the gallbladder enter the small intestine in response to the hormone
cholecystokinin , which is produced in the small intestine in response to the presence of nutrients . Secretin , another hormone produced in the small intestine
, causes additional effects on the pancreas , where it promotes the release of bicarbonate into the duodenum in order to neutralize the potentially harmful acid
coming from the stomach .
</item 5>

<item 6>
Human digestive system
The mucus component lubricates the walls of the intestine . When the digested food particles are reduced enough in size and composition , they can be absorbed
by the intestinal wall and carried to the bloodstream . The first receptacle for this chyme is the duodenal bulb . From here it passes into the first of the
three sections of the small intestine , the duodenum . ( The next section is the jejunum and the third is the ileum ) . The duodenum is the first and shortest
section of the small intestine . It is a hollow , jointed C - shaped tube connecting the stomach to the jejunum . It starts at the duodenal bulb and ends at the
suspensory muscle of duodenum . The attachment of the suspensory muscle to the diaphragm is thought to help the passage of food by making a wider angle at its
attachment . Most food digestion takes place in the small intestine . Segmentation contractions act to mix and move the chyme more slowly in the small intestine
allowing more time for absorption ( and these continue in the large intestine ) .
</item 6>

<item 7>
Small intestine
The three major classes of nutrients that undergo digestion are proteins , lipids ( fats ) and carbohydrates : Proteins are degraded into small peptides and
amino acids before absorption . Chemical breakdown begins in the stomach and continues in the small intestine . Proteolytic enzymes , including trypsin and
chymotrypsin , are secreted by the pancreas and cleave proteins into smaller peptides . Carboxypeptidase , which is a pancreatic brush border enzyme , splits
one amino acid at a time . Aminopeptidase and dipeptidase free the end amino acid products . Lipids ( fats ) are degraded into fatty acids and glycerol .
Pancreatic lipase breaks down triglycerides into free fatty acids and monoglycerides . Pancreatic lipase works with the help of the salts from the bile secreted
by the liver and stored in the gall bladder . Bile salts attach to triglycerides to help emulsify them , which aids access by pancreatic lipase .
</item 7>

<item 8>
Small intestine
This occurs because the lipase is water - soluble but the fatty triglycerides are hydrophobic and tend to orient towards each other and away from the watery
intestinal surroundings . The bile salts emulsify the triglycerides in the watery surroundings until the lipase can break them into the smaller components that
are able to enter the villi for absorption . Some carbohydrates are degraded into simple sugars , or monosaccharides ( e.g. , glucose ) . Pancreatic amylase
breaks down some carbohydrates ( notably starch ) into oligosaccharides . Other carbohydrates pass undigested into the large intestine and further handling by
intestinal bacteria . Brush border enzymes take over from there . The most important brush border enzymes are dextrinase and glucoamylase , which further break
down oligosaccharides . Other brush border enzymes are maltase , sucrase and lactase . Lactase is absent in some adult humans and , for them , lactose , like
most poly - saccharides , is not digested in the small intestine . Some carbohydrates , such as cellulose , are not digested at all , despite being made of
multiple glucose units .
</item 8>

<item 9>
Human digestive system
The large intestine includes the rectum and anal canal . Small intestine ( edit ) Lower GI tract - 3 ) Small intestine ; 5 ) Cecum ; 6 ) Large intestine
Duodenum Food starts to arrive in the small intestine one hour after it is eaten , and after two hours the stomach has emptied . Until this time the food is
termed a bolus . It then becomes the partially digested semi-liquid termed chyme . In the small intestine , the pH becomes crucial ; it needs to be finely
balanced in order to activate digestive enzymes . The chyme is very acidic , with a low pH , having been released from the stomach and needs to be made much
more alkaline . This is achieved in the duodenum by the addition of bile from the gall bladder combined with the bicarbonate secretions from the pancreatic duct
and also from secretions of bicarbonate - rich mucus from duodenal glands known as Brunner 's glands . The chyme arrives in the intestines having been released
from the stomach through the opening of the pyloric sphincter . The resulting alkaline fluid mix neutralises the gastric acid which would damage the lining of
the intestine .
</item 9>

<item 10>
Human digestive system
This produces a bolus which can be swallowed down the esophagus and into the stomach . Here it is mixed with gastric juice until it passes into the duodenum
where it is mixed with a number of enzymes produced by the pancreas . Saliva also contains a catalytic enzyme called amylase which starts to act on food in the
mouth . Another digestive enzyme called lingual lipase is secreted by some of the lingual papillae on the tongue and also from serous glands in the main
salivary glands . Digestion is helped by the mastication of food by the teeth and also by the muscular actions of peristalsis and segmentation contractions .
Gastric juice in the stomach is essential for the continuation of digestion as is the production of mucus in the stomach . Peristalsis is the rhythmic
contraction of muscles that begins in the esophagus and continues along the wall of the stomach and the rest of the gastrointestinal tract . This initially
results in the production of chyme which when fully broken down in the small intestine is absorbed as chyle into the lymphatic system . Most of the digestion of
food takes place in the small intestine .
</item 10>
=== END ITEM id=49ff720ff8e9439e ===

=== ITEM id=9d3bbda6585c8154 ===
Gold sentences and facts:
Sentence 0: Old Smokey is a euphemistic name given to the state prison electric chair in New Jersey, which is on display at the New Jersey State Police Museum.
  Fact 0.0: Old Smokey is a euphemistic name for the state prison electric chair in New Jersey.
  Fact 0.1: The New Jersey state prison electric chair, called Old Smokey, is on display at the New Jersey State Police Museum.
Sentence 1:  The chair's most notorious victim was Richard Hauptmann, the man executed in the chair after being found guilty of abducting and killing Charles Augustus Lindbergh, Jr. in 1932, the 20-month-old son of famous aviators Charles Lindbergh and Anne Morrow Lindbergh "(see Lindbergh kidnapping)".
  Fact 1.0: The chair's most notorious victim was Richard Hauptmann.
  Fact 1.1: Richard Hauptmann was executed in the chair.
  Fact 1.2: Richard Hauptmann was found guilty of abducting and killing Charles Augustus Lindbergh, Jr.
  Fact 1.3: The abduction and killing of Charles Augustus Lindbergh, Jr. happened in 1932.
  Fact 1.4: Charles Augustus Lindbergh, Jr. was 20 months old.
  Fact 1.5: Charles Augustus Lindbergh, Jr. was the son of famous aviators Charles Lindbergh and Anne Morrow Lindbergh.
  Fact 1.6: The case is referred to as the Lindbergh kidnapping (see Lindbergh kidnapping).
Sentence 2:  The Lindbergh kidnapping became known as "The Crime of the Century".
  Fact 2.0: The Lindbergh kidnapping became known as 'The Crime of the Century'.

Retrieved items:
<item 1>
Copsi
Osulf, however, only ruled as earl until that autumn, when he was killed by an outlaw he was tracking.
</item 1>

<item 2>
Shady Deal at Sunny Acres
"Shady Deal at Sunny Acres", starring James Garner and Jack Kelly, remains one of the most famous and widely discussed episodes of the Western comedy television
series "Maverick".

 Written by series creator Roy Huggins (teleplay) and Douglas Heyes (story) and directed by Leslie H. Martinson, this 1958 second season episode depicts gambler
Bret Maverick (James Garner) being swindled by a crooked banker (John Dehner) after depositing the proceeds from a late-night poker game.

 He then surreptitiously recruits his brother Bart Maverick (Jack Kelly) and a host of other acquaintances to mount an elaborate sting operation to recover the
money.
</item 2>

<item 3>
Johnny Jack Nounes
Johnny Jack Nounes, also known as the "Beau Brummell of Galveston", was an organized crime boss in Galveston, Texas, United States, during the early 1900s.

 He, with one-armed George Musey, led the Downtown Gang, one of the two gangs which controlled most of the Galveston Crime Syndicate until the early 1930s.

 They fought for control of the island against the rival Beach Gang led by Ollie Quinn and Dutch Voight.

 As the prohibition era began, his gang came to be one of the dominant forces in the Galveston Crime Syndicate.

 Galveston became the main port of entry for liquor supply in Texas and many parts of the Midwest.
</item 3>

<item 4>
Criminal law in the Waite Court
Notable cases include "United States v. Cruikshank" (1875), "United States v. Reese" (1875), "Reynolds v. United States" (1878), "Wilkerson v. Utah" (1879), the
"Trade-Mark Cases" (1879), "Strauder v. West Virginia" (1880), "Pace v. Alabama" (1883), "United States v. Harris" (1883), "Ex parte Crow Dog" (1883), "Hurtado
v. California" (1884), "Clawson v. United States" (1885), "Yick Wo v. Hopkins" (1886), "United States v. Kagama" (1886), "Ker v. Illinois" (1886), and "Mugler
v. Kansas" (1887).
</item 4>

<item 5>
Edward Fitzgerald (barrister)
Edward Hamilton Fitzgerald CBE QC is an English barrister who specialises in criminal law, public law, and international human rights law.

 His work against the death penalty has led him to represent despised criminals such as: Myra Hindley, a perpetrator in the Moors murders; Mary Bell, a child
killer; Maxine Carr; Jon Venables, one of James Bulger's killers; various IRA prisoners; and Abu Hamza, the controversial Muslim cleric.

 Fitzgerald is currently the joint head of Doughty Street Chambers along with Geoffrey Robertson QC.

 Fitzgerald has been called to the Bar in a number of jurisdictions including Belize, Grenada and St Vincent, and has been granted rights of audience to appear
in cases in Hong Kong, Trinidad and Tobago, St Lucia, Bahamas, and the British Virgin Islands.

 He is also a trustee and patron of a number of charities including The Death Penalty Project and The Longford Trust.
</item 5>

<item 6>
Richard Hauptmann
Bruno Richard Hauptmann (November 26, 1899 – April 3, 1936) was a German-born carpenter who was convicted of the abduction and murder of the 20-month-old son of
aviator Charles Lindbergh and his wife Anne Morrow Lindbergh.

 The Lindbergh kidnapping became known as "The Crime of the Century".

 Hauptmann proclaimed his innocence to the end, but he was convicted of first degree murder and executed in 1936 in the electric chair at the New Jersey State
Prison.
</item 6>

<item 7>
Old Sparky
Old Sparky is the nickname of the electric chairs in Arkansas, Connecticut, Florida, Georgia, Illinois, Kentucky, Nebraska, New York, Ohio, Oklahoma, South
Carolina, Texas, Virginia, and West Virginia.

 Old Smokey was the nickname of the electric chairs used in New Jersey, Pennsylvania, and Tennessee.
</item 7>

<item 8>
Convicted (1950 film)
Convicted is a 1950 American crime film noir directed by Henry Levin starring Glenn Ford and Broderick Crawford.

 It was the third Columbia Pictures film adaptation of the 1929 stage play "The Criminal Code" by Martin Flavin, following Howard Hawk's "The Criminal Code"
(1931) and John Brahm's "Penitentiary" (1938).
</item 8>

<item 9>
Smiley face murder theory
The Smiley face murder theory (variations include Smiley face murders, Smiley face killings, Smiley face gang, and others) is a theory advanced by two retired
New York City detectives, Kevin Gannon and Anthony Duarte, that a number of young men found dead in bodies of water across several Midwestern American states
over the last decade did not accidentally drown, as concluded by law enforcement agencies, but were victims of a serial killer or killers.

 The term "smiley face" became connected to the alleged murders when it was made public that the police had discovered graffiti depicting a smiley face near
locations where they think the killer dumped the bodies in at least a dozen of the cases.

 The response of law enforcement investigators and other experts to Gannon and Duarte's theory has been largely skeptical.
</item 9>

<item 10>
The Last Mile (play)
The Last Mile is a Broadway play by John Wexley that ran for 289 performances from February 13, 1930 to October 1930 at the Sam H. Harris Theatre.

 It was produced by Herman Shumlin and staged by Chester Erskine.

 It is set in the death row wing of a prison.

 The lead role of John "Killer" Mears was first played by Spencer Tracy, and it was the role that bought him to the attention of Hollywood.

 It was later played for a time by Clark Gable.

 The play was adapted into a 1932 film starring Preston Foster and into a 1959 film starring Mickey Rooney.
</item 10>

<item 11>
Cordelia Botkin
Cordelia Botkin (1854 – March 7, 1910) was an American murderer who sent a box of poisoned candy to her ex-lover's wife.

 This was the first American prosecution for a crime which took place in two different jurisdictions, as Botkin had sent the poison from California, but it was
received in Delaware.
</item 11>

<item 12>
James Poe
James Poe (October 4, 1921 – January 24, 1980) was an American film and television screenwriter.

 He is best known for his work on the movies "Around the World in 80 Days" for which he jointly won an Academy Award in 1956, "Cat on a Hot Tin Roof", "Summer
and Smoke", "Lilies of the Field", and "They Shoot Horses, Don't They?

".
</item 12>

<item 13>
The Journalist and the Murderer
The Journalist and the Murderer is a study by Janet Malcolm about the ethics of journalism, published by Alfred A. Knopf/Random House in 1990.

 It is an examination of the professional choices that shape a work of non-fiction, as well as a rumination on the morality that underpins the journalistic
enterprise.

 The journalist in question is Joe McGinniss; the murderer is the former Special Forces captain Dr. Jeffrey R. MacDonald, who became the subject of McGinniss'
1983 book "Fatal Vision".
</item 13>

<item 14>
Sten Forshufvud
Sten Gabriel Bernhard Forshufvud (9 February 1903 – 25 June 1985) was a Swedish dentist and physician, and amateur toxicologist (expert on poisons) who
formulated and supported the controversial theory that Napoleon was assassinated by a member of his entourage while in exile.

 He wrote a book, in Swedish, about this in 1961, which was translated the following year as "Who Killed Napoleon?"

 He later published his ideas in English, in the 1983 book "Assassination At St. Helena: The Poisoning Of Napoleon Bonaparte," a book on whose authorship Ben
Weider, co-author (with David Hapgood) of the book "The Murder Of Napoleon," published the year earlier, which also advanced Forshufvud's ideas, collaborated.
</item 14>

<item 15>
Joe McGinniss
Joseph R. McGinniss, Sr. (December 9, 1942 – March 10, 2014), known as Joe McGinniss, was an American non-fiction writer and novelist.

 The author of twelve books, he first came to prominence with the best-selling "The Selling of the President 1968" which described the marketing of
then-presidential candidate Richard Nixon.

 He is popularly known for his trilogy of bestselling true crime books — "Fatal Vision", "Blind Faith" and "Cruel Doubt" — which were adapted into TV miniseries
in the 1980s and 90s.

 His last book was "The Rogue: Searching for the Real Sarah Palin", an account of Sarah Palin, the former governor of Alaska who was the 2008 Republican
vice-presidential nominee.
</item 15>

<item 16>
The Big House (1930 film)
The Big House is a 1930 American Pre-Code crime drama film directed by George W. Hill, released by Metro-Goldwyn-Mayer, and starring Chester Morris, Wallace
Beery, Lewis Stone and Robert Montgomery.

 The supporting cast features Leila Hyams, George F. Marion, J. C. Nugent, Karl Dane and Tom Kennedy.

 The story and dialogue were written by Frances Marion, with additional dialogue by Joe Farnham and Martin Flavin.

 The story was inspired by a spate of prison riots in 1929 and resulting federal investigation.

 In response, George Hill wrote a twenty-seven page story treatment called "The Reign of Terror: A Story of Crime and Punishment".

 Irving Thalberg gave the go ahead for the screenplay and assigned Frances Marion to work with George Hill.
</item 16>

<item 17>
Midnight Mystery
Midnight Mystery is a 1930 American mystery film directed by George B. Seitz, from a screenplay by Beulah Marie Dix, adapted from the play, "Hawk Island", by
Howard Irving Young.

 Betty Compson starred, leading an ensemble cast which included Hugh Trevor, Lowell Sherman, Rita La Roy, Ivan Lebedeff, Raymond Hatton, June Clyde and Marcelle
Corday.
</item 17>

<item 18>
The entries cover pornographic publisher Auguste Brancart; Albert Camus, his absurdist philosophy, Nobel Prize, fiction and essays opposing nihilism and capital
punishment; and his biographers. Other topics include the disputed Smiley Face murder theory; Joe McGinniss, Jeffrey MacDonald and the Fatal Vision controversy;
the Guantánamo memoir Enemy Combatant; New Zealand’s Parker–Hulme case and Mazengarb Report; the Lindbergh kidnapping; Nazi collaborator Christian de
</item 18>

<item 19>
Old Smokey
Old Smokey is a euphemistic name given to the state prison electric chair in New Jersey, which is on display at the New Jersey State Police Museum.

 The chair's most notorious victim was Richard Hauptmann, the man executed in the chair after being found guilty of abducting and killing Charles Augustus
Lindbergh, Jr. in 1932, the 20-month-old son of famous aviators Charles Lindbergh and Anne Morrow Lindbergh "(see Lindbergh kidnapping)".
</item 19>

<item 20>
James Marcello
James J. Marcello (born December 13, 1943), also known variously as Little Jimmy, Jimmy Light and as Jimmy the Man Marcello, is an imprisoned crime boss who was
a front boss for the Chicago Outfit criminal organization in the 1980s, 1990s and early 2000s.

 Organized crime observers identified Marcello as a figurehead during that period while the organization's day-to-day operations actually were run by John “No
Nose” DiFronzo, Joseph “Joey the Clown” Lombardo, Joseph “Joe the Builder” Andriacchi and Angelo J. LaPietra.

 Marcello is the Cousin of Michael Hayes Marcello, and a cousin of Robert Urbinatti.

 He is also the father of Rocco Marcello.
</item 20>
=== END ITEM id=9d3bbda6585c8154 ===
